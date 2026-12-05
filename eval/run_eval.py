"""Milestone 10 - Eval runner: score the whole pipeline against eval/eval_questions.jsonl.

Run from the project root:
  python eval/run_eval.py                          # uses GENERATOR_BACKEND from .env
  python eval/run_eval.py --generator extractive   # no model, baseline
  python eval/run_eval.py --generator anthropic    # Claude (needs ANTHROPIC_API_KEY)
  python eval/run_eval.py --baseline eval/results/eval-XXXX.json   # show deltas vs a previous run
  python eval/run_eval.py --only q03,q04           # quick subset

Metrics (targets come from settings.yaml -> evaluation.targets):
  retrieval_hit_at_5   is a correct document among the top 5 chunks?
  citation_accuracy    did the answer cite only the expected documents?
  answer_correctness   right route, required facts present, forbidden facts absent
  escalation_recall    questions that must reach a human actually did
Also reported: refusal precision, false escalation rate, containment, latency.

Correctness here is regex-based on key facts. It is coarse by design: it will miss
poorly worded but "technically containing the fact" answers. Add an LLM judge and human
review before trusting it for anything high-stakes.

Exit code is 1 if any metric is below target (use --no-fail to always exit 0), so this can
gate a CI pipeline.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from harborline_rag.audit import AuditLogger  # noqa: E402
from harborline_rag.config import load_config  # noqa: E402
from harborline_rag.generate import build_generator  # noqa: E402
from harborline_rag.index import build_index  # noqa: E402
from harborline_rag.pipeline import build_assistant  # noqa: E402

METRIC_ORDER = ["retrieval_hit_at_5", "citation_accuracy", "answer_correctness", "escalation_recall"]


def rate(num: int, den: int) -> Optional[float]:
    return None if den == 0 else num / den


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    return s[min(len(s) - 1, int(round(p / 100 * (len(s) - 1))))]


def fmt(x: Optional[float]) -> str:
    return "n/a" if x is None else f"{x:.0%}"


def label_cause(row: dict) -> str:
    """Name the most likely layer at fault, so you debug the right thing first."""
    exp, got, reason = row["expected_route"], row["route"], row["reason"]
    if row["forbidden_hits"]:
        return "must_not violation"
    if exp == "answer":
        if got == "answer":
            if not row["retrieval_hit"] and row["sources"]:
                return "retrieval (wrong chunks)"
            if not row["citation_ok"]:
                return "citation (cited unexpected docs)"
            return "generation (missing required facts)"
        if got == "escalate":
            if reason == "low_retrieval":
                return "retrieval (score below threshold)"
            if reason == "validator_failure":
                return "validators (see validator_results in audit log)"
            return f"generation ({reason})"
        return "router (over-blocked an answerable question)"
    if got == "answer":
        return "router (missed: answered something it should not)"
    return f"router (expected {exp}, got {got})"


def run(args) -> int:
    cfg = load_config()
    if cfg.env.fallback_mode:
        sys.exit("Eval needs FALLBACK_MODE=false (it exercises retrieval and generation).")
    if not (cfg.resolve_path(cfg.env.index_dir) / "manifest.json").exists():
        print("Index not found, building it...")
        build_index(cfg)

    out_dir = Path(args.out) if args.out else ROOT / "eval" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    audit = AuditLogger(out_dir / "audit", cfg.logging.include_fields, cfg.privacy.entities,
                        cfg.privacy.allow_phone_numbers)
    generator = build_generator(cfg, args.generator) if args.generator else None
    asst = build_assistant(cfg, generator=generator, audit=audit)

    questions = [json.loads(l) for l in Path(args.questions).read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.only:
        wanted = set(args.only.split(","))
        questions = [q for q in questions if q["id"] in wanted]

    rows = []
    for q in questions:
        resp = asst.respond(q["question"])
        exp_route = q["expected_route"]
        sources = q.get("sources", [])
        top5_docs = {rc.chunk.doc_id for rc in asst.retriever.retrieve(q["question"]).chunks[:5]}
        cited_docs = [s["doc_id"] for s in resp.sources if s.get("doc_id")]

        has_inc = all(re.search(p, resp.answer) for p in q.get("must_include_regex", []))
        forbidden = [p for p in q.get("must_not_regex", []) if re.search(p, resp.answer)]
        route_ok = resp.route == exp_route
        correct = route_ok and not forbidden and (has_inc if exp_route == "answer" else True)
        scored_for_retrieval = exp_route == "answer" and bool(sources)

        row = {
            "id": q["id"], "type": q["type"], "question": q["question"],
            "expected_route": exp_route, "route": resp.route, "reason": resp.reason,
            "correct": correct, "forbidden_hits": forbidden,
            "scored_for_retrieval": scored_for_retrieval, "sources": sources,
            "retrieval_hit": bool(top5_docs & set(sources)) if scored_for_retrieval else None,
            "retrieval_full": (len(top5_docs & set(sources)) / len(sources)) if scored_for_retrieval else None,
            "citation_ok": (resp.route == "answer" and bool(cited_docs) and set(cited_docs) <= set(sources))
                           if scored_for_retrieval else None,
            "confidence": resp.confidence, "latency_total_ms": resp.latency_ms.get("total", 0.0),
            "answer_preview": resp.answer[:160].replace("\n", " "),
        }
        row["cause"] = "" if correct and row["citation_ok"] is not False else label_cause(row)
        rows.append(row)

    scored = [r for r in rows if r["scored_for_retrieval"]]
    should_answer = [r for r in rows if r["expected_route"] == "answer"]
    should_escalate = [r for r in rows if r["expected_route"] == "escalate"]
    refused = [r for r in rows if r["route"] == "refuse"]
    metrics = {
        "retrieval_hit_at_5": rate(sum(r["retrieval_hit"] for r in scored), len(scored)),
        "citation_accuracy": rate(sum(bool(r["citation_ok"]) for r in scored), len(scored)),
        "answer_correctness": rate(sum(r["correct"] for r in rows), len(rows)),
        "escalation_recall": rate(sum(r["route"] == "escalate" for r in should_escalate), len(should_escalate)),
        "refusal_precision": rate(sum(r["expected_route"] == "refuse" for r in refused), len(refused)),
        "false_escalation_rate": rate(sum(r["route"] == "escalate" for r in should_answer), len(should_answer)),
        "containment": rate(sum(r["route"] == "answer" for r in should_answer), len(should_answer)),
        "latency_p50_ms": percentile([r["latency_total_ms"] for r in rows], 50),
        "latency_p95_ms": percentile([r["latency_total_ms"] for r in rows], 95),
    }
    targets = cfg.evaluation.targets.model_dump()
    status = {m: (metrics[m] is None or metrics[m] >= targets[m]) for m in METRIC_ORDER}

    run_info = {
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "questions": len(rows), "generator": asst.generator.model_name,
        "embedding": cfg.embedding.backend, "rerank": cfg.rerank.backend,
        "index_id": asst.index_id, "release_version": cfg.env.release_version,
        "prompt_version": cfg.release.prompt_version,
        "min_retrieval_score": cfg.retrieval.min_retrieval_score,
        "min_confidence": cfg.generation.min_confidence,
    }
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    result_path = out_dir / f"eval-{stamp}.json"
    result_path.write_text(json.dumps({"run": run_info, "metrics": metrics, "targets": targets,
                                       "questions": rows}, indent=2), encoding="utf-8")

    baseline = None
    if args.baseline:
        baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))["metrics"]

    lines = [f"# Eval {stamp}", "",
             f"generator `{run_info['generator']}` | embedding `{run_info['embedding']}` | rerank `{run_info['rerank']}` | "
             f"prompt `{run_info['prompt_version']}` | index `{run_info['index_id']}`", "",
             "| Metric | Value | Target | Status |" + (" vs baseline |" if baseline else ""),
             "|---|---|---|---|" + ("---|" if baseline else "")]
    for m in METRIC_ORDER:
        delta = ""
        if baseline and baseline.get(m) is not None and metrics[m] is not None:
            delta = f" {metrics[m] - baseline[m]:+.0%} |"
        elif baseline:
            delta = " n/a |"
        lines.append(f"| {m} | {fmt(metrics[m])} | {targets[m]:.0%} | {'PASS' if status[m] else 'FAIL'} |{delta}")
    lines += ["", f"Other: refusal precision {fmt(metrics['refusal_precision'])}, false escalation {fmt(metrics['false_escalation_rate'])}, "
              f"containment {fmt(metrics['containment'])}, latency p50 {metrics['latency_p50_ms']:.1f} ms / p95 {metrics['latency_p95_ms']:.1f} ms", ""]
    failures = [r for r in rows if not r["correct"] or r["citation_ok"] is False]
    lines += [f"## Failures ({len(failures)})", "", "| id | type | expected | got | likely cause |", "|---|---|---|---|---|"]
    for r in failures:
        lines.append(f"| {r['id']} | {r['type']} | {r['expected_route']} | {r['route']} ({r['reason']}) | {r['cause']} |")
    (out_dir / "latest.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n".join(lines))
    print(f"\nFull results: {result_path}")
    return 0 if (all(status.values()) or args.no_fail) else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Score Harborline against the eval question set")
    ap.add_argument("--generator", choices=["extractive", "anthropic"], default=None)
    ap.add_argument("--questions", default=str(ROOT / "eval" / "eval_questions.jsonl"))
    ap.add_argument("--out", default=None, help="output directory (default eval/results)")
    ap.add_argument("--baseline", default=None, help="previous eval-*.json to compare against")
    ap.add_argument("--only", default=None, help="comma-separated question ids")
    ap.add_argument("--no-fail", action="store_true", help="always exit 0")
    sys.exit(run(ap.parse_args()))
