"""Tests for harborline_rag.pii.

Three kinds of test, and a good PII suite needs all three:
  1. True positives  - real PII is caught.
  2. True negatives  - ordinary banking text is NOT touched (false positives are
                       a real cost: they corrupt answers and logs).
  3. Behaviour       - redaction format, counts, idempotence, allowlist, no raw values.
"""
import dataclasses
from pathlib import Path

import pytest

from harborline_rag.pii import PIIMatch, contains_pii, detect_pii, redact

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def entities_in(text, **kw):
    return sorted({m.entity for m in detect_pii(text, **kw)})


# ---------- 1. true positives ----------
@pytest.mark.parametrize(
    "text, expected",
    [
        ("My SSN is 123-45-6789", "ssn"),
        ("ssn 123 45 6789 please check", "ssn"),
        ("my social security number is 123456789", "ssn"),
        ("ITIN: 912-70-1234", "itin"),
        ("my itin is 912701234", "itin"),
        ("card 4111 1111 1111 1111", "card_number"),
        ("card 4111-1111-1111-1111", "card_number"),
        ("My account number is 123456789012", "bank_account"),
        ("routing 021000021", "bank_account"),
        ("email me at jane.doe+bank@example.com", "email"),
        ("call me at (214) 555-0187", "phone"),
        ("call 214-555-0187", "phone"),
        ("call +1 214 555 0187", "phone"),
        ("my OTP is 482913", "one_time_code"),
        ("verification code: 482913", "one_time_code"),
        ("my PIN 4829", "one_time_code"),
        ("the code is 482913", "one_time_code"),
    ],
)
def test_detects_pii(text, expected):
    assert entities_in(text) == [expected]


# ---------- 2. true negatives (must NOT be flagged) ----------
@pytest.mark.parametrize(
    "text",
    [
        "Everyday Checking has a $12 monthly fee.",
        "The 12-month CD pays 4.40% APY with a $500 minimum.",
        "Effective 2026-01-01, see doc KB-006.",
        "Deposits are insured up to $250,000 per depositor.",
        "The Premier fee is waived with $15,000 in combined balances.",
        "My ZIP code 75098 is in Wylie.",
        "Apply within 30 calendar days; it takes about 10 minutes.",
        "I have 2 accounts and want a third.",
        "4111 1111 1111 1112",        # fails the Luhn check, so not a card
        "000-12-3456",                 # invalid SSN area
        "666-12-3456",                 # invalid SSN area
        "900-12-3456",                 # 9xx area but middle digits not a valid ITIN range
    ],
)
def test_does_not_flag_normal_text(text):
    assert detect_pii(text) == []


# ---------- 3. behaviour ----------
def test_redact_replaces_values_and_keeps_context():
    r = redact("My SSN is 123-45-6789, email a@b.com")
    assert r.text == "My SSN is [REDACTED_SSN], email [REDACTED_EMAIL]"
    assert r.counts == {"ssn": 1, "email": 1}
    assert r.found


def test_context_detectors_keep_the_keyword():
    r = redact("my social security number is 123456789")
    assert r.text == "my social security number is [REDACTED_SSN]"


def test_raw_value_never_survives():
    text = "SSN 123-45-6789 card 4111 1111 1111 1111 acct 123456789012 otp 482913"
    out = redact(text).text
    for raw in ["123-45-6789", "4111 1111 1111 1111", "123456789012", "482913"]:
        assert raw not in out


def test_redaction_is_idempotent():
    once = redact("SSN 123-45-6789 and a@b.com").text
    assert redact(once).text == once


def test_clean_text_is_unchanged():
    text = "What is the monthly fee for Everyday Checking?"
    r = redact(text)
    assert r.text == text and not r.found and r.counts == {}


def test_only_requested_entities_are_redacted():
    r = redact("SSN 123-45-6789 and a@b.com", entities=["email"])
    assert "123-45-6789" in r.text and "[REDACTED_EMAIL]" in r.text


def test_unknown_entity_raises():
    with pytest.raises(ValueError):
        detect_pii("x", entities=["passport"])


def test_overlap_prefers_higher_priority_entity():
    # A valid SSN-shaped value must not also be reported as a phone number.
    matches = detect_pii("123-45-6789")
    assert [m.entity for m in matches] == ["ssn"]


def test_allowlisted_phone_numbers_are_kept():
    text = "Call us at 1-800-555-0142 or 214-555-0187."
    r = redact(text, allow_phone_numbers=["1-800-555-0142"])
    assert "1-800-555-0142" in r.text
    assert "214-555-0187" not in r.text


def test_match_objects_hold_no_raw_value():
    names = [f.name for f in dataclasses.fields(PIIMatch)]
    assert names == ["entity", "start", "end"]


def test_contains_pii():
    assert contains_pii("SSN 123-45-6789")
    assert not contains_pii("What is the APY?")


# ---------- 4. integration: the real knowledge base must pass through untouched ----------
def test_knowledge_base_is_not_corrupted_by_redaction():
    raw_dir = PROJECT_ROOT / "data" / "raw"
    files = sorted(raw_dir.glob("*.md"))
    if not files:
        pytest.skip("data/raw is empty")
    bank_numbers = ["1-800-555-0100", "1-800-555-0142", "1-800-555-0177"]
    for f in files:
        text = f.read_text(encoding="utf-8")
        result = redact(text, allow_phone_numbers=bank_numbers)
        assert result.text == text, f"{f.name} was altered: {result.counts}"
