"""PII detection and redaction (regex baseline).

Purpose: make sure sensitive customer data is removed from text BEFORE it is logged
or sent to a third-party model (requirements SF-1 and SF-4).

Design choices:
  * Pure functions, no imports from config. The caller passes the entity list from
    config (cfg.privacy.entities). This keeps the module easy to test and reuse.
  * Matches store only entity type and position, never the raw value, so a match
    object can be logged safely.
  * Context-based detectors (SSN, account numbers, one-time codes) redact only the
    digits and keep the keyword, so the sentence still makes sense to the model.
  * Candidate matches are validated (Luhn check for cards, area-code rules for phones,
    invalid SSN ranges) to cut false positives on dollar amounts, dates, and rates.

Known limits (this is a baseline, not a complete DLP system):
  * Does not detect names or street addresses. That needs an NER model such as
    Microsoft Presidio or an approved enterprise DLP service.
  * Free-text codes without a nearby keyword are not detected.
  * Unusual formats (spelled-out digits, digits split across messages) are missed.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Iterable, Optional

# Highest priority first. When two matches overlap, the higher priority one wins.
ENTITY_PRIORITY = [
    "ssn", "itin", "card_number", "bank_account", "one_time_code", "email", "phone",
]


@dataclass(frozen=True)
class PIIMatch:
    """Location of a detected item. Deliberately holds no copy of the value."""
    entity: str
    start: int
    end: int


@dataclass(frozen=True)
class RedactionResult:
    text: str
    counts: dict  # entity name -> number redacted

    @property
    def found(self) -> bool:
        return bool(self.counts)


# ---------- validators ----------
def _digits(s: str) -> str:
    return re.sub(r"\D", "", s)


def _luhn_ok(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _valid_card(raw: str) -> bool:
    d = _digits(raw)
    return 13 <= len(d) <= 19 and _luhn_ok(d)


def _normalize_phone(raw: str) -> str:
    d = _digits(raw)
    if len(d) == 11 and d.startswith("1"):
        d = d[1:]
    return d


def _valid_phone(raw: str) -> bool:
    d = _normalize_phone(raw)
    return len(d) == 10 and d[0] in "23456789"


# ---------- detectors ----------
@dataclass(frozen=True)
class _Detector:
    entity: str
    pattern: re.Pattern
    group: int = 0                      # which regex group is the sensitive part
    validator: Optional[Callable[[str], bool]] = None


_DETECTORS = [
    # SSN: 3-2-4 with matching separators; excludes area 000, 666, and 9xx (9xx is ITIN range).
    _Detector("ssn", re.compile(r"(?<!\d)(?!000|666|9\d\d)\d{3}([- ])\d{2}\1\d{4}(?!\d)")),
    # SSN as 9 plain digits, only when a keyword is nearby.
    _Detector("ssn", re.compile(
        r"\b(?:ssn|social\s+security(?:\s+(?:number|no\.?|#))?|social)\b[^\d\n]{0,15}(\d{9})(?!\d)",
        re.I), group=1),
    # ITIN: starts with 9, middle two digits in the IRS-issued ranges.
    _Detector("itin", re.compile(
        r"(?<!\d)9\d{2}([- ])(?:5\d|6[0-5]|7\d|8[0-8]|9[0-2]|9[4-9])\1\d{4}(?!\d)")),
    _Detector("itin", re.compile(r"\bitin\b[^\d\n]{0,15}(\d{9})(?!\d)", re.I), group=1),
    # Card numbers: 13-19 digits with optional spaces/dashes, must pass Luhn.
    _Detector("card_number", re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)"), validator=_valid_card),
    # Bank account / routing numbers: only when preceded by a keyword.
    _Detector("bank_account", re.compile(
        r"\b(?:account|acct|routing|aba)\b(?:\s*(?:number|num|no\.?|#))?[^\d\n]{0,15}(\d{6,17})(?!\d)",
        re.I), group=1),
    # One-time codes / PINs: only when a keyword is nearby (generic "code" is excluded
    # on purpose so ZIP codes and promo codes are not redacted).
    _Detector("one_time_code", re.compile(
        r"\b(?:otp|one[- ]time(?:\s+(?:code|passcode|password|pin))?|passcode|"
        r"(?:verification|security|confirmation|login|sms|text)\s+code|pin)\b[^\d\n]{0,15}(\d{4,8})(?!\d)",
        re.I), group=1),
    _Detector("one_time_code", re.compile(r"\bcode\s+(?:is|was|:)\s*(\d{4,8})(?!\d)", re.I), group=1),
    _Detector("email", re.compile(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")),
    # US phone numbers.
    _Detector("phone", re.compile(
        r"(?<!\d)(?:\+?1[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]?\d{3}[\s.-]?\d{4}(?!\d)"),
        validator=_valid_phone),
]


def detect_pii(
    text: str,
    entities: Optional[Iterable[str]] = None,
    allow_phone_numbers: Iterable[str] = (),
) -> list[PIIMatch]:
    """Return non-overlapping PII matches, sorted by position.

    entities: which entity types to look for (default: all). Pass cfg.privacy.entities.
    allow_phone_numbers: public numbers that must NOT be redacted, e.g. the bank's own
        support lines, so answers still show them.
    """
    active = set(entities) if entities is not None else set(ENTITY_PRIORITY)
    unknown = active - set(ENTITY_PRIORITY)
    if unknown:
        raise ValueError(f"Unknown PII entities: {sorted(unknown)}")
    allowed = {_normalize_phone(n) for n in allow_phone_numbers}

    candidates: list[PIIMatch] = []
    for det in _DETECTORS:
        if det.entity not in active:
            continue
        for m in det.pattern.finditer(text):
            value = m.group(det.group)
            if det.validator and not det.validator(value):
                continue
            if det.entity == "phone" and _normalize_phone(value) in allowed:
                continue
            candidates.append(PIIMatch(det.entity, m.start(det.group), m.end(det.group)))

    candidates.sort(key=lambda c: (ENTITY_PRIORITY.index(c.entity), c.start))
    accepted: list[PIIMatch] = []
    for c in candidates:
        if all(c.end <= a.start or c.start >= a.end for a in accepted):
            accepted.append(c)
    return sorted(accepted, key=lambda c: c.start)


def redact(
    text: str,
    entities: Optional[Iterable[str]] = None,
    allow_phone_numbers: Iterable[str] = (),
) -> RedactionResult:
    """Replace each detected item with [REDACTED_<ENTITY>]."""
    matches = detect_pii(text, entities, allow_phone_numbers)
    parts: list[str] = []
    counts: dict = {}
    last = 0
    for m in matches:
        parts.append(text[last:m.start])
        parts.append(f"[REDACTED_{m.entity.upper()}]")
        counts[m.entity] = counts.get(m.entity, 0) + 1
        last = m.end
    parts.append(text[last:])
    return RedactionResult("".join(parts), counts)


def contains_pii(text: str, entities: Optional[Iterable[str]] = None) -> bool:
    return bool(detect_pii(text, entities))
