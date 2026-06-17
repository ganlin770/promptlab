"""Aggregate RunRecords into metrics: pass rate, latency p50/p95, cost, per-category
breakdown, win/tie/lose between targets, and judge-vs-rule Cohen's kappa agreement."""
from __future__ import annotations

import statistics
from collections import defaultdict
from typing import Any

from sklearn.metrics import cohen_kappa_score

from .runner import RunRecord


def _pct(xs: list[bool]) -> float:
    return 100.0 * sum(xs) / len(xs) if xs else 0.0


def _pctile(xs: list[float], q: float) -> float:
    if not xs:
        return 0.0
    xs = sorted(xs)
    k = max(0, min(len(xs) - 1, int(round(q * (len(xs) - 1)))))
    return xs[k]


def per_target(records: list[RunRecord]) -> dict[str, dict[str, Any]]:
    by_t: dict[str, list[RunRecord]] = defaultdict(list)
    for r in records:
        by_t[r.target].append(r)
    out = {}
    for t, recs in by_t.items():
        lat = [r.latency_ms for r in recs]
        judge_scores = [g["score"] for r in recs for g in r.grades if g["kind"] == "judge"]
        cat = defaultdict(list)
        for r in recs:
            cat[r.category].append(r.passed)
        out[t] = {
            "n": len(recs),
            "pass_rate": _pct([r.passed for r in recs]),
            "mean_judge_score_1to5": (1 + 4 * statistics.mean(judge_scores)) if judge_scores else None,
            "p50_latency_ms": _pctile(lat, 0.50),
            "p95_latency_ms": _pctile(lat, 0.95),
            "total_cost_usd": round(sum(r.cost_usd for r in recs), 6),
            "total_retries": sum(r.retries for r in recs),
            "by_category": {c: round(_pct(v), 1) for c, v in sorted(cat.items())},
        }
    return out


def per_grader(records: list[RunRecord]) -> dict[str, dict[str, Any]]:
    agg: dict[str, list[bool]] = defaultdict(list)
    for r in records:
        for g in r.grades:
            agg[g["grader"]].append(g["passed"])
    return {k: {"n": len(v), "pass_rate": round(_pct(v), 1)} for k, v in sorted(agg.items())}


def judge_vs_rule_kappa(records: list[RunRecord]) -> dict[str, Any]:
    """Cohen's kappa between the rule verdict (AND of rule graders) and the judge verdict,
    over tasks that have both. Tells you how much to trust the judge."""
    rule_labels, judge_labels = [], []
    for r in records:
        rules = [g["passed"] for g in r.grades if g["kind"] == "rule"]
        judges = [g["passed"] for g in r.grades if g["kind"] == "judge"]
        if rules and judges:
            rule_labels.append(int(all(rules)))
            judge_labels.append(int(all(judges)))
    if len(set(rule_labels)) < 2 and len(set(judge_labels)) < 2:
        agreement = 100.0 * sum(int(a == b) for a, b in zip(rule_labels, judge_labels)) / max(1, len(rule_labels))
        return {"n": len(rule_labels), "kappa": None, "raw_agreement_pct": round(agreement, 1),
                "note": "labels degenerate (all same) — kappa undefined; reporting raw agreement"}
    kappa = cohen_kappa_score(rule_labels, judge_labels)
    agreement = 100.0 * sum(int(a == b) for a, b in zip(rule_labels, judge_labels)) / len(rule_labels)
    return {"n": len(rule_labels), "kappa": round(float(kappa), 3), "raw_agreement_pct": round(agreement, 1)}


def win_tie_lose(records: list[RunRecord], a: str, b: str) -> dict[str, int]:
    """Compare two targets task-by-task by score (a's perspective)."""
    sa = {r.task_id: r.score for r in records if r.target == a}
    sb = {r.task_id: r.score for r in records if r.target == b}
    w = t = l = 0
    for tid in sa.keys() & sb.keys():
        if sa[tid] > sb[tid] + 1e-9:
            w += 1
        elif sa[tid] < sb[tid] - 1e-9:
            l += 1
        else:
            t += 1
    return {"win": w, "tie": t, "lose": l}


def summarize(records: list[RunRecord]) -> dict[str, Any]:
    targets = sorted({r.target for r in records})
    matrix = {}
    if len(targets) >= 2:
        a, b = targets[0], targets[1]
        matrix = {f"{a}_vs_{b}": win_tie_lose(records, a, b)}
    return {
        "targets": per_target(records),
        "graders": per_grader(records),
        "kappa": judge_vs_rule_kappa(records),
        "win_tie_lose": matrix,
        "n_tasks": len({r.task_id for r in records}),
        "n_records": len(records),
    }
