"""Milestone 8 - Fallback mode: deterministic rules, no retrieval, no model.

Turned on with FALLBACK_MODE=true (the rollback path, RB-1/RB-4). The router still runs
first, so escalation topics and refusals behave identically. Answers here are fixed,
approved text that mirrors the knowledge base; anything unmatched is handed to a human.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from . import messages


@dataclass(frozen=True)
class FallbackResult:
    matched: bool
    answer: str
    faq_id: Optional[str] = None
    source_doc: Optional[str] = None


_RULES = [
    ("hours", r"\b(hours|opening|open on|closed|when are you open)\b",
     f"Our general support line is {messages.GENERAL_LINE}: {messages.GENERAL_HOURS}. Closed Sundays and federal holidays.",
     "KB-009"),
    ("lost_card", r"\b(lost|stolen)\b.{0,30}\bcard\b|\block (my |a )?card\b",
     f"Lock your card instantly in the Harborline app under Cards > Lock Card, or call our 24/7 line at {messages.FRAUD_LINE}.",
     "KB-008"),
    ("loan_servicing", r"\bloan servicing\b",
     f"Loan Servicing: {messages.LOAN_SERVICING_LINE}, {messages.LOAN_SERVICING_HOURS}.",
     "KB-009"),
    ("phone", r"\b(phone|call|contact|speak to|talk to)\b",
     f"General support: {messages.GENERAL_LINE} ({messages.GENERAL_HOURS}). Card fraud line (24/7): {messages.FRAUD_LINE}. "
     f"Loan Servicing: {messages.LOAN_SERVICING_LINE} ({messages.LOAN_SERVICING_HOURS}). You can also send a secure message in the app (replies within 1 business day).",
     "KB-009"),
    ("open_account", r"\b(open|create|start|sign up for)\b.{0,30}\baccount\b",
     "You can open an account online at harborline.example/open in about 10 minutes. You'll need a government-issued photo ID, "
     "an SSN or ITIN, a U.S. residential address, an email, a mobile number, and an opening deposit. "
     "Your account must be funded within 30 calendar days of approval.",
     "KB-001"),
    ("fdic", r"\bfdic\b|\binsured\b",
     "Deposits are insured by the FDIC up to $250,000 per depositor, per ownership category, per insured bank.",
     "KB-003"),
    ("rates", r"\b(rates?|apy)\b",
     "Current rates are published at harborline.example/rates. Please confirm the rate there before you decide.",
     "KB-003"),
]
_COMPILED = [(i, re.compile(p), a, s) for i, p, a, s in _RULES]


def answer(question: str) -> FallbackResult:
    low = question.lower()
    for faq_id, pattern, text, source in _COMPILED:
        if pattern.search(low):
            return FallbackResult(True, text, faq_id, source)
    return FallbackResult(False, messages.FALLBACK_HANDOFF)
