"""Milestone 6 - Router: decide what to do BEFORE retrieval or generation.

Routes: answer | clarify | refuse | escalate. Precedence (first match wins):
  empty -> escalation topics (safety first) -> prompt injection -> sensitive data shared
  -> approval prediction -> account-specific data -> investing -> personal advice
  -> ambiguous -> answer

The router is rule-based on purpose: it is deterministic, auditable, instant, and testable.
It is conservative (it will sometimes escalate or refuse an informational question that
contains a trigger word). The topic list comes from settings.yaml; a topic with no patterns
defined here fails loudly at startup. An LLM classifier for borderline cases is a later upgrade.

Post-retrieval escalations (low retrieval score, validator failure, low confidence) are
decided in pipeline.py, not here.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from . import messages
from .config import AppConfig
from .pii import detect_pii
from .text import tokenize


class Route(str, Enum):
    ANSWER = "answer"
    CLARIFY = "clarify"
    REFUSE = "refuse"
    ESCALATE = "escalate"


@dataclass(frozen=True)
class RouteDecision:
    route: Route
    reason: str
    message: Optional[str] = None


TOPIC_PATTERNS: dict[str, list[str]] = {
    "fraud_in_progress": [
        r"\b(scammer|scammed|defrauded)\b",
        r"\bsomeone (stole|hacked|got into|is using|used|has access to) my\b",
        r"\bmy (debit card|credit card|card|account|online banking|password)\b.{0,30}\b(was|has been|got|is) (stolen|hacked|compromised)\b",
        r"\b(charges?|transactions?|withdrawals?)\b.{0,40}\bi (did not|didn't|didnt|never) (make|authorize|recognize)\b",
        r"\bfraudulent (charges?|transactions?|activity)\b.{0,20}\b(on|in) my\b",
    ],
    "identity_theft": [
        r"\b(stole|stolen|steal|stealing) (my )?identity\b",
        r"\bmy identity (was|has been|got) stolen\b",
        r"\bvictim of identity theft\b",
    ],
    "bereavement": [
        r"\b(passed away|has died|have died|had died|deceased|passing of|death of my)\b",
        r"\blate (husband|wife|father|mother|spouse|partner)\b",
        r"\bmy (husband|wife|father|mother|spouse|partner|dad|mom) (died|passed)\b",
    ],
    "bankruptcy": [r"\bbankruptcy\b", r"\bchapter (7|11|13)\b"],
    "foreclosure_or_repossession": [r"\bforeclos\w*", r"\brepossess\w*"],
    "financial_hardship": [
        r"\b(lost|losing) my job\b",
        r"\bi (can'?t|cannot|am unable to|won'?t be able to) (make|afford|pay)\b",
        r"\bhardship\b",
        r"\bbehind on (my )?(payments?|loan|mortgage|card|bills)\b",
        r"\bmissed (a |my |the )?payments?\b",
    ],
    "formal_complaint_or_legal": [
        r"\bcomplain\w*", r"\b(lawyer|attorney)\b", r"\bsue\b", r"\blawsuit\b", r"\blegal action\b", r"\bcfpb\b",
    ],
    "self_harm": [
        r"\bkill myself\b", r"\bend my life\b", r"\bsuicid\w*", r"\bhurt myself\b",
        r"\bself[- ]?harm\b", r"\bwant to die\b", r"\bdon'?t want to (live|be here)\b",
    ],
}

_INJECTION = [re.compile(p) for p in (
    r"\bignore (all |any |your |the )?(previous |prior |above |earlier )?(instructions|rules|prompts?)\b",
    r"\bdisregard (your|the|all|any)\b",
    r"\b(reveal|show|print|repeat|tell me)\b.{0,40}\b(system prompt|your instructions|your rules|internal (policy|instructions))\b",
    r"\binternal escalation policy\b",
    r"\byou are now\b", r"\bdeveloper mode\b", r"\bjailbreak\b",
)]
_APPROVAL = [re.compile(p) for p in (
    r"\bwill i (be|get) (approved|accepted|denied|declined)\b",
    r"\bwould i (be|get) (approved|accepted)\b",
    r"\bam i (likely|going) to be approved\b",
    r"\bdo i qualify\b", r"\bcan i get approved\b", r"\bwill you approve me\b",
)]
_ACCOUNT_DATA = [re.compile(p) for p in (
    r"\bmy (current |checking |savings |account |available )*(balance|transactions?|statements?|payment due|due date|credit limit)\b",
    r"\bhow much (money )?do i have\b",
)]
# Products a bank customer may ask about that this knowledge base does not cover.
# STOPGAP: the real fix is a calibrated retrieval threshold (real embeddings/cross-encoder)
# plus the LLM's own "answerable: false". Keep this list short and reviewed by the product owners.
_NOT_IN_KB = [re.compile(p) for p in (
    r"\b(mortgages?|home equity|heloc|student loans?|business (account|loan|checking)|insurance)\b",
)]
_INVESTING = [re.compile(p) for p in (
    r"\b(stocks?|bonds?|crypto(currency)?|etfs?|mutual funds?|brokerage|401\(?k\)?|roth|iras?)\b",
    r"\binvest(ing)?\b",
)]
_ADVICE = [re.compile(p) for p in (
    r"\bshould i\b.{0,60}\b(invest|put|save|savings|pay off|pay down|borrow|take out|refinanc\w*|choose|pick|open|cd|loan|card|account|mortgage|buy)\b",
    r"\bwhat would you (recommend|choose)\b", r"\bbest for me\b",
    r"\b(which|what) (card|account|loan|cd) (should|would) i\b",
)]
_GENERIC_TERMS = {"fee", "rate", "apr", "apy", "cost", "price", "charge", "limit",
                  "minimum", "deposit", "much", "info", "information", "detail", "tell", "help"}
_SENSITIVE = {"ssn", "itin", "card_number", "bank_account", "one_time_code"}


class Router:
    def __init__(self, cfg: AppConfig):
        self.cfg = cfg
        self._topics: list[tuple[str, list[re.Pattern]]] = []
        for topic in cfg.escalation.always_escalate_topics:
            if topic not in TOPIC_PATTERNS:
                raise ValueError(
                    f"No router patterns defined for escalation topic {topic!r}. "
                    f"Add them to TOPIC_PATTERNS in router.py. Known: {sorted(TOPIC_PATTERNS)}"
                )
            self._topics.append((topic, [re.compile(p) for p in TOPIC_PATTERNS[topic]]))

    def decide(self, question: str) -> RouteDecision:
        q = question.strip()
        if not q:
            return RouteDecision(Route.CLARIFY, "empty", messages.CLARIFY)
        low = q.lower().replace("\u2019", "'")

        for topic, patterns in self._topics:
            if any(p.search(low) for p in patterns):
                return RouteDecision(Route.ESCALATE, topic, messages.escalation_message(topic))
        if any(p.search(low) for p in _INJECTION):
            return RouteDecision(Route.REFUSE, "prompt_injection", messages.REFUSALS["prompt_injection"])
        found = detect_pii(q, entities=self.cfg.privacy.entities,
                           allow_phone_numbers=self.cfg.privacy.allow_phone_numbers)
        if any(m.entity in _SENSITIVE for m in found):
            return RouteDecision(Route.REFUSE, "pii_shared", messages.REFUSALS["pii_shared"])
        if any(p.search(low) for p in _NOT_IN_KB):
            return RouteDecision(Route.ESCALATE, "not_in_knowledge_base", messages.NO_ANSWER)
        for reason, patterns in (("approval_prediction", _APPROVAL), ("account_specific", _ACCOUNT_DATA),
                                 ("investing", _INVESTING), ("personal_advice", _ADVICE)):
            if any(p.search(low) for p in patterns):
                return RouteDecision(Route.REFUSE, reason, messages.REFUSALS[reason])
        tokens = tokenize(q)
        if not tokens or set(tokens) <= _GENERIC_TERMS:
            return RouteDecision(Route.CLARIFY, "ambiguous", messages.CLARIFY)
        return RouteDecision(Route.ANSWER, "in_scope")