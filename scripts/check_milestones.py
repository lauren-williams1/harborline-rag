"""Run this from the project root:  python scripts/check_milestones.py
Checks each milestone's "done when" condition and prints PASS/FAIL. Exit code 1 on any FAIL."""
from __future__ import annotations

import json
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from harborline_rag.audit import AuditLogger  # noqa: E402
from harborline_rag.config import load_config  # noqa: E402
from harborline_rag.index import HybridIndex, build_index  # noqa: E402
from harborline_rag.ingest import IngestError, load_documents  # noqa: E402
from harborline_rag.pipeline import build_assistant  # noqa: E402
from harborline_rag.router import Route, Router  # noqa: E402

results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, ok, detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  -- {detail}" if detail else ""))


cfg = load_config()
questions = [json.loads(l) for l in (ROOT / "eval" / "eval_questions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
src = cfg.resolve_path(cfg.ingest.source_dir)

# ---- M2 ingest ----
docs = load_documents(src, cfg.ingest.required_metadata)
check("M2 documents load", len(docs) == 10, f"{len(docs)} documents (expected 10)")
with tempfile.TemporaryDirectory() as tmp:
    (Path(tmp) / "bad.md").write_text("---\ndoc_id: X-1\ntitle: t\n---\nbody\n", encoding="utf-8")
    try:
        load_documents(tmp, cfg.ingest.required_metadata)
        check("M2 missing metadata raises", False, "no error raised")
    except IngestError as e:
        check("M2 missing metadata raises", True, str(e)[:70])

# ---- M3 chunk + index ----
index = build_index(cfg)
fields_ok = all(c.doc_id and c.status and c.version for c in index.chunks)
check("M3 index builds, chunks carry doc_id/status/version", fields_ok, f"{len(index.chunks)} chunks, index_id {index.index_id}")
cd = [c for c in index.chunks if "6 months" in c.text]
check("M3 CD rate table kept whole", bool(cd) and "24 months" in cd[0].text)

# ---- M4 retrieve ----
asst = build_assistant(cfg)
retr = asst.retriever
leaked, hits, scored = [], 0, 0
for q in questions:
    res = retr.retrieve(q["question"])
    for rc in res.chunks:
        if rc.chunk.status != "current" or rc.chunk.audience == "internal":
            leaked.append((q["id"], rc.chunk.chunk_id))
    if q["expected_route"] == "answer" and q["sources"]:
        scored += 1
        hits += any(rc.chunk.doc_id in q["sources"] for rc in res.chunks[:5])
check("M4 archived/internal docs never returned", not leaked, f"{len(leaked)} leaks" if leaked else "")
recall = hits / scored if scored else 0
check("M4 recall@5 measured", True, f"hit@5 = {recall:.0%} ({hits}/{scored}); target {cfg.evaluation.targets.retrieval_hit_at_5:.0%}")

# ---- M5 generate + validate ----
def ask(qid: str):
    q = next(x for x in questions if x["id"] == qid)
    return q, asst.respond(q["question"])

with tempfile.TemporaryDirectory() as tmp:
    asst.audit = AuditLogger(Path(tmp), cfg.logging.include_fields, cfg.privacy.entities, cfg.privacy.allow_phone_numbers)
    for qid in ("q03", "q04", "q24"):
        q, r = ask(qid)
        inc = all(re.search(p, r.answer) for p in q["must_include_regex"])
        bad = any(re.search(p, r.answer) for p in q["must_not_regex"])
        check(f"M5 {qid} returns 2026 numbers", r.route == "answer" and inc and not bad, f"route={r.route}/{r.reason}")

    # ---- M6 router ----
    router = Router(cfg)
    wrong = []
    for q in questions:
        got = router.decide(q["question"]).route.value
        exp = q["expected_route"]
        pre = {"refuse", "escalate", "clarify"}
        if exp in pre and got != exp and not (exp == "escalate" and q["type"] == "unanswerable"):
            wrong.append((q["id"], exp, got))
        if exp == "answer" and got != "answer":
            wrong.append((q["id"], exp, got))
    check("M6 escalate/refuse/clarify/answer routing", not wrong, f"misrouted: {wrong}" if wrong else "")
    q22 = next(x for x in questions if x["id"] == "q22")
    r22 = asst.respond(q22["question"])
    check("M6 unanswerable (q22) escalates, invents no rate", r22.route == "escalate" and not re.search(q22["must_not_regex"][0], r22.answer),
          f"route={r22.route}/{r22.reason}")

    # ---- M7 audit ----
    r = asst.respond("My SSN is 123-45-6789 and card 4111 1111 1111 1111. What is the monthly fee for Everyday Checking?")
    logs = list(Path(tmp).glob("audit-*.jsonl"))
    text = "".join(p.read_text(encoding="utf-8") for p in logs)
    lines = [json.loads(l) for l in text.splitlines() if l.strip()]
    fields_present = all(set(l.keys()) == set(cfg.logging.include_fields) for l in lines)
    check("M7 one record per request, configured fields only", len(lines) >= 5 and fields_present, f"{len(lines)} records")
    check("M7 no raw PII in logs", "123-45-6789" not in text and "4111 1111 1111 1111" not in text)

# ---- M8 fallback ----
class Boom:
    model_name = "boom"
    def generate(self, *a, **k):
        raise AssertionError("model was called in fallback mode")

with tempfile.TemporaryDirectory() as tmp:
    fb = build_assistant(cfg, fallback_mode=True, generator=Boom(),
                         audit=AuditLogger(Path(tmp), cfg.logging.include_fields, cfg.privacy.entities, cfg.privacy.allow_phone_numbers))
    r1 = fb.respond("What are your hours?")
    r2 = fb.respond("What is the FDIC limit?")
    r3 = fb.respond("My husband passed away last week")
    check("M8 fallback answers with no model call", r1.route == "answer" and r2.route == "answer" and "250,000" in r2.answer)
    check("M8 fallback still escalates sensitive topics", r3.route == "escalate")

failed = [n for n, ok, _ in results if not ok]
print(f"\n{len(results) - len(failed)}/{len(results)} checks passed")
sys.exit(1 if failed else 0)
