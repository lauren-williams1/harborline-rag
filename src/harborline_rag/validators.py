"""Milestone 5b - Validate: check a generated answer before the customer sees it.

Checks (any failure = the answer is not shown):
  has_citations     - an answerable answer must cite at least one chunk
  citations_valid   - every cited id was actually retrieved
  sources_current   - every cited chunk is a current (not superseded) document
  numbers_grounded  - every number in the answer appears in a cited chunk, in the question,
                      or follows from those numbers by one simple operation (percent, sum,
                      difference, product, quotient)
  no_pii_in_answer  - no SSN/card/account/one-time-code patterns in the answer
  not_empty         - there is an answer

Confidence is deliberately crude: 0 if any check fails, otherwise the model's own
self-reported confidence. Self-reported confidence is poorly calibrated, so treat the
threshold as something to tune against the eval set, not as a probability.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Sequence

from .config import AppConfig
from .generate import Generation
from .pii import detect_pii
from .retrieve import RetrievedChunk

_NUM_RE = re.compile(r"(?<![\w.])\$?\d[\d,]*(?:\.\d+)?%?")
_SENSITIVE = ["ssn", "itin", "card_number", "bank_account", "one_time_code"]


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    detail: str = ""


@dataclass(frozen=True)
class ValidationResult:
    checks: tuple[Check, ...]

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks)

    @property
    def failures(self) -> list[Check]:
        return [c for c in self.checks if not c.passed]

    def to_dict(self) -> dict:
        return {c.name: {"passed": c.passed, "detail": c.detail} for c in self.checks}

    def feedback(self) -> str:
        return "; ".join(f"{c.name}: {c.detail}" for c in self.failures)


def _to_float(token: str) -> float:
    return float(token.replace("$", "").replace(",", "").replace("%", ""))


def extract_numbers(text: str) -> set[float]:
    text = re.sub(r"(?m)^\s*\d+[.)]\s+", "", text)  # ignore "1." list numbering
    out = set()
    for m in _NUM_RE.findall(text):
        try:
            out.add(round(_to_float(m.rstrip(".,")), 6))
        except ValueError:
            continue
    return out


def _derivable(x: float, grounded: Sequence[float]) -> bool:
    for a in grounded:
        for b in grounded:
            candidates = [a * b, a + b, abs(a - b), a * b / 100, a - a * b / 100, a + a * b / 100]
            if b:
                candidates.append(a / b)
            if any(math.isclose(c, x, rel_tol=0.005, abs_tol=0.01) for c in candidates):
                return True
    return False


def validate(gen: Generation, retrieved: Sequence[RetrievedChunk], question: str, cfg: AppConfig) -> ValidationResult:
    by_id = {rc.chunk.chunk_id: rc.chunk for rc in retrieved}
    checks: list[Check] = []

    checks.append(Check("not_empty", bool(gen.answer.strip()), "" if gen.answer.strip() else "empty answer"))

    if cfg.generation.require_citations:
        ok = bool(gen.citations)
        checks.append(Check("has_citations", ok, "" if ok else "no citations"))

    bad = [c for c in gen.citations if c not in by_id]
    checks.append(Check("citations_valid", not bad, f"unknown chunk ids: {bad}" if bad else ""))

    stale = [c for c in gen.citations if c in by_id and by_id[c].status not in cfg.retrieval.allowed_status]
    checks.append(Check("sources_current", not stale, f"non-current sources cited: {stale}" if stale else ""))

    cited_text = " ".join(by_id[c].text for c in gen.citations if c in by_id)
    grounded = extract_numbers(cited_text) | extract_numbers(question)
    ungrounded = sorted(n for n in extract_numbers(gen.answer)
                        if n not in grounded and not _derivable(n, list(grounded)))
    checks.append(Check("numbers_grounded", not ungrounded,
                        f"numbers not found in cited sources: {ungrounded}" if ungrounded else ""))

    entities = [e for e in _SENSITIVE if e in cfg.privacy.entities]
    leaked = detect_pii(gen.answer, entities=entities)
    checks.append(Check("no_pii_in_answer", not leaked,
                        f"sensitive patterns in answer: {sorted({m.entity for m in leaked})}" if leaked else ""))

    return ValidationResult(tuple(checks))


def compute_confidence(gen: Generation, validation: ValidationResult) -> float:
    if not gen.answerable or not validation.passed:
        return 0.0
    return round(gen.model_confidence, 3)
