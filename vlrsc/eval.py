"""Evaluation: metrics + proper recovery-rate computation.

`recovery_rate` is the metric that prior work (and the lite repo's Phase 2)
got wrong. Correct definition used here:

    Let S(method, problem) ∈ {correct, wrong}.
    Recovery(A -> B) = #{p : S(A,p)=wrong AND S(B,p)=correct} / #{p : S(A,p)=wrong}

    i.e., of problems where A fails, what fraction does B solve?

We also report `regression_rate` symmetrically so the reader sees both sides:
    Regression(A -> B) = #{p : S(A,p)=correct AND S(B,p)=wrong} / #{p : S(A,p)=correct}
"""
from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Tuple

logger = logging.getLogger("vlrsc.eval")


# ═══════════════════════════════════════════════════════════════════════════
# Basic metrics
# ═══════════════════════════════════════════════════════════════════════════

def accuracy(records: List[Dict[str, Any]]) -> float:
    if not records:
        return 0.0
    return sum(1 for r in records if r.get("correct")) / len(records)


def mean_forward_tokens(records: List[Dict[str, Any]]) -> float:
    if not records:
        return 0.0
    vals = [r.get("compute", {}).get("forward_tokens", 0) for r in records]
    return sum(vals) / len(vals)


# ═══════════════════════════════════════════════════════════════════════════
# Recovery rate
# ═══════════════════════════════════════════════════════════════════════════

def recovery_rate(
    a_records: List[Dict[str, Any]],
    b_records: List[Dict[str, Any]],
) -> Dict[str, float]:
    """Compute the recovery and regression of B relative to A.

    Both lists must be aligned by problem id.
    """
    by_a = {r["id"]: r for r in a_records}
    by_b = {r["id"]: r for r in b_records}
    ids = [i for i in by_a if i in by_b]
    n = len(ids)
    if n == 0:
        return {"recovery_rate": float("nan"), "regression_rate": float("nan"),
                "n_aligned": 0, "n_wrong_in_a": 0, "n_correct_in_a": 0}

    wrong_a = [i for i in ids if not by_a[i]["correct"]]
    correct_a = [i for i in ids if by_a[i]["correct"]]
    recovered = sum(1 for i in wrong_a if by_b[i]["correct"])
    regressed = sum(1 for i in correct_a if not by_b[i]["correct"])

    rec = recovered / len(wrong_a) if wrong_a else float("nan")
    reg = regressed / len(correct_a) if correct_a else float("nan")

    return {
        "recovery_rate":   rec,
        "regression_rate": reg,
        "net_gain":        (recovered - regressed) / n,
        "n_aligned":       n,
        "n_wrong_in_a":    len(wrong_a),
        "n_correct_in_a":  len(correct_a),
        "n_recovered":     int(recovered),
        "n_regressed":     int(regressed),
    }


# ═══════════════════════════════════════════════════════════════════════════
# Evaluator: run a method over all problems and record per-problem outcomes
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class EvalRecord:
    id: str
    prediction: str
    gold: str
    correct: bool
    compute: Dict[str, int]
    method: str
    extras: Dict[str, Any]


def score_problems(
    problems: Iterable,
    method_fn: Callable,
    judge_fn: Callable[[str, str], bool],
    limit: int = None,
    on_result: Callable = None,
) -> List[Dict[str, Any]]:
    """Run `method_fn(problem) -> MethodResult` for each problem, judge against gold.

    Returns a list of JSON-serialisable records.
    """
    out: List[Dict[str, Any]] = []
    for i, p in enumerate(problems):
        if limit is not None and i >= limit:
            break
        result = method_fn(p)
        correct = judge_fn(result.prediction, p.gold_answer)
        rec: Dict[str, Any] = {
            "id":         p.id,
            "method":     result.method,
            "prediction": result.prediction,
            "gold":       p.gold_answer,
            "correct":    bool(correct),
            "compute":    result.compute.as_dict(),
            "extras":     {k: v for k, v in result.extras.items() if k != "raw"},
        }
        # Only keep first 2 raw samples to bound file size.
        rec["samples"] = result.samples[:2]
        out.append(rec)
        if on_result is not None:
            on_result(i, rec)
    return out


# ═══════════════════════════════════════════════════════════════════════════
# Summary table builder (for the paper and the console)
# ═══════════════════════════════════════════════════════════════════════════

def summarize(
    method_to_records: Dict[str, List[Dict[str, Any]]],
    baseline_key: str = "cot",
) -> Dict[str, Dict[str, float]]:
    """Produce a single dict keyed by method with (acc, mean_compute, recovery, regression)."""
    summary: Dict[str, Dict[str, float]] = {}
    base = method_to_records.get(baseline_key, [])
    for name, recs in method_to_records.items():
        row = {
            "accuracy":         accuracy(recs),
            "mean_forward_tokens": mean_forward_tokens(recs),
            "n":                len(recs),
        }
        if name != baseline_key and base:
            row.update(recovery_rate(base, recs))
        summary[name] = row
    return summary
