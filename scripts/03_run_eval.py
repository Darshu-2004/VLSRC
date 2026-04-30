#!/usr/bin/env python3
"""Unified evaluation driver: runs CoT / SC / VLRSC-BoN / VLRSC-Grad / VLRSC-Full.

Example:
    python scripts/03_run_eval.py --config configs/gsm8k.yaml
    python scripts/03_run_eval.py --config configs/math500.yaml --methods cot,vlrsc_grad,vlrsc_full
    python scripts/03_run_eval.py --config configs/humaneval.yaml --methods cot,vlrsc_bon,vlrsc_grad

Outputs go to outputs/<dataset>/<timestamp>/:
    - per_method/<method>.jsonl       (per-problem records)
    - summary.json                    (metrics table)
    - config.yaml                     (resolved config)
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from dataclasses import asdict
from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, List

import torch
import yaml
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from vlrsc.data import build_prompt, load_dataset_by_name, Problem
from vlrsc.eval import recovery_rate, score_problems, summarize
from vlrsc.inference import (
    run_best_of_n,
    run_cot,
    run_self_consistency,
    run_vlrsc_full,
    run_vlrsc_grad,
)
from vlrsc.latent_loop import GradCorrectConfig
from vlrsc.models import LM
from vlrsc.utils import (
    extract_gsm8k_answer,
    extract_math_answer,
    load_yaml,
    numeric_equal,
    run_humaneval_test,
    save_json,
    save_jsonl,
    seed_all,
)
from vlrsc.verifier import load_verifier_checkpoint


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("run_eval")


# ═══════════════════════════════════════════════════════════════════════════
# Per-dataset judges + answer extractors + stop strings
# ═══════════════════════════════════════════════════════════════════════════

def get_task_helpers(dataset: str, code_timeout_s: float = 5.0):
    dataset = dataset.lower()
    if dataset == "gsm8k":
        return {
            "extract":    extract_gsm8k_answer,
            "eq":         numeric_equal,
            "stop":       ["Question:", "\nQuestion:"],
            "judge":      lambda pred, gold: numeric_equal(pred, gold),
        }
    if dataset in ("math", "math500"):
        return {
            "extract":    extract_math_answer,
            "eq":         numeric_equal,
            "stop":       ["Problem:", "\nProblem:"],
            "judge":      lambda pred, gold: (
                numeric_equal(pred, gold) or (pred is not None and pred.strip() == gold.strip())
            ),
        }
    if dataset == "humaneval":
        # For code, the "prediction" is the raw completion; judging runs tests.
        def _identity(x): return x
        def _code_judge(pred, gold):  # only used if somebody calls it; real judge uses test runner
            return False
        return {
            "extract":    _identity,
            "eq":         lambda a, b: a == b,
            "stop":       ["```", "\n\n\n"],   # stop at closing fence or triple blank line
            "judge":      _code_judge,
        }
    raise ValueError(f"Unknown dataset {dataset}")


def run_code_judge(pred: str, gold: str, problem: Problem, timeout_s: float = 5.0) -> bool:
    """HumanEval judge: build a program from the model completion + problem prompt,
    run the HumanEval check(). Handles the common case where the model returns the
    full function; otherwise, the function signature is prepended from the problem.
    """
    src = pred.strip()
    # Strip markdown fences if present
    if src.startswith("```"):
        src = src.split("```")[1]
        if src.startswith("python"):
            src = src[len("python"):]
    # Strategy A: if the model produced a full function body starting with 'def',
    # use that directly.
    if "def " + problem.meta["entry_point"] in src:
        program = src
    else:
        # Strategy B: append the completion body to the problem's prompt so it
        # becomes a valid function.
        program = problem.meta["prompt_fn"] + src
    ok, msg = run_humaneval_test(
        program=program,
        test=problem.meta["test"],
        entry_point=problem.meta["entry_point"],
        timeout_s=timeout_s,
    )
    return ok


# ═══════════════════════════════════════════════════════════════════════════
# Build method closures
# ═══════════════════════════════════════════════════════════════════════════

def make_method(name: str, lm: LM, verifier, cfg: Dict, helpers: Dict) -> Callable[[Problem], Any]:
    gen_cfg = cfg["generation"]
    inf_cfg = cfg["inference"]
    grad_cfg = GradCorrectConfig(
        grad_steps  = cfg["latent_loop"]["grad_steps"],
        alpha       = cfg["latent_loop"]["alpha"],
        noise_std   = cfg["latent_loop"]["noise_std"],
        num_thoughts= cfg["latent_loop"]["num_thoughts"],
        project_grad= cfg["latent_loop"]["project_grad"],
    )

    def _run(problem: Problem):
        prompt = build_prompt(cfg["data"]["dataset"], lm.tokenizer, problem.question)
        if name == "cot":
            return run_cot(lm, prompt, helpers["extract"],
                           max_new_tokens=gen_cfg["max_new_tokens"],
                           temperature=gen_cfg["temperature"],
                           top_p=gen_cfg["top_p"],
                           do_sample=gen_cfg["do_sample"],
                           stop_strings=helpers["stop"])
        if name == "sc":
            return run_self_consistency(
                lm, prompt, helpers["extract"], helpers["eq"],
                k=inf_cfg["sc_k"],
                max_new_tokens=gen_cfg["max_new_tokens"],
                temperature=gen_cfg["temperature"],
                top_p=gen_cfg["top_p"],
                stop_strings=helpers["stop"])
        if name == "vlrsc_bon":
            return run_best_of_n(
                lm, verifier, prompt, helpers["extract"],
                k=inf_cfg["bon_k"],
                max_new_tokens=gen_cfg["max_new_tokens"],
                temperature=gen_cfg["temperature"],
                top_p=gen_cfg["top_p"],
                stop_strings=helpers["stop"])
        if name == "vlrsc_grad":
            return run_vlrsc_grad(
                lm, verifier, prompt, helpers["extract"],
                grad_cfg=grad_cfg,
                max_new_tokens=gen_cfg["max_new_tokens"],
                temperature=gen_cfg["temperature"],
                top_p=gen_cfg["top_p"],
                do_sample=gen_cfg["do_sample"],
                stop_strings=helpers["stop"])
        if name == "vlrsc_full":
            return run_vlrsc_full(
                lm, verifier, prompt, helpers["extract"], helpers["eq"],
                k=inf_cfg["bon_k"],
                grad_cfg=grad_cfg,
                max_new_tokens=gen_cfg["max_new_tokens"],
                temperature=gen_cfg["temperature"],
                top_p=gen_cfg["top_p"],
                stop_strings=helpers["stop"])
        raise ValueError(f"Unknown method: {name}")

    return _run


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--methods", default=None,
                    help="Comma-sep list; overrides config. E.g. cot,sc,vlrsc_bon")
    ap.add_argument("--max-problems", type=int, default=None,
                    help="Override data.max_problems")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--verifier-ckpt", default=None,
                    help="Override verifier.pretrained")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    if args.methods:
        cfg["inference"]["methods"] = [m.strip() for m in args.methods.split(",")]
    if args.max_problems is not None:
        cfg["data"]["max_problems"] = args.max_problems
    if args.verifier_ckpt:
        cfg["verifier"]["pretrained"] = args.verifier_ckpt

    seed_all(cfg["inference"]["seed"])

    # Output dir
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir) if args.out_dir else Path(
        cfg["eval"]["save_dir"]) / cfg["data"]["dataset"] / ts
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "per_method").mkdir(exist_ok=True)
    logger.info(f"Output dir: {out_dir}")

    # Persist resolved config
    with open(out_dir / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    # Load LM
    lm = LM(name=cfg["model"]["name"], dtype=cfg["model"]["dtype"])

    # Load verifier (required for BoN / Grad / Full)
    verifier = None
    need_verifier = any(m in cfg["inference"]["methods"]
                        for m in ["vlrsc_bon", "vlrsc_grad", "vlrsc_full"])
    if need_verifier:
        vpath = cfg["verifier"]["pretrained"]
        if not vpath or not Path(vpath).exists():
            raise SystemExit(
                f"Verifier checkpoint not found at {vpath}. "
                f"Either set verifier.pretrained in config, or retrain via "
                f"scripts/02_train_verifier.py."
            )
        verifier, _meta = load_verifier_checkpoint(
            vpath, device=lm.device, expected_input_dim=lm.hidden_size,
        )

    # Load dataset
    problems = load_dataset_by_name(
        cfg["data"]["dataset"],
        split=cfg["data"]["split"],
        max_problems=cfg["data"]["max_problems"],
    )
    logger.info(f"Loaded {len(problems)} problems from {cfg['data']['dataset']}")

    helpers = get_task_helpers(cfg["data"]["dataset"],
                               code_timeout_s=cfg.get("eval", {}).get("code_timeout_s", 5.0))

    is_code = cfg["data"]["dataset"] == "humaneval"

    # Run each method
    all_records: Dict[str, List[Dict]] = {}
    for method_name in cfg["inference"]["methods"]:
        logger.info(f"=== Running method: {method_name} ===")
        method_fn = make_method(method_name, lm, verifier, cfg, helpers)

        if is_code:
            judge = lambda pred, gold, p=None: run_code_judge(
                pred, gold, p, cfg.get("eval", {}).get("code_timeout_s", 5.0))
        else:
            judge = helpers["judge"]

        # Iterate with progress bar, write JSONL incrementally for crash-resume.
        jsonl_path = out_dir / "per_method" / f"{method_name}.jsonl"
        records: List[Dict] = []
        with open(jsonl_path, "w") as f:
            for p in tqdm(problems, desc=method_name):
                result = method_fn(p)
                if is_code:
                    correct = run_code_judge(
                        result.prediction, p.gold_answer, p,
                        cfg.get("eval", {}).get("code_timeout_s", 5.0))
                else:
                    correct = bool(judge(result.prediction, p.gold_answer))
                rec = {
                    "id":         p.id,
                    "method":     result.method,
                    "prediction": result.prediction,
                    "gold":       p.gold_answer,
                    "correct":    bool(correct),
                    "compute":    result.compute.as_dict(),
                    "extras":     {k: v for k, v in result.extras.items() if k != "raw"},
                    "samples":    result.samples[:2],
                }
                records.append(rec)
                f.write(json.dumps(rec, default=str) + "\n")
                f.flush()
        all_records[method_name] = records
        acc = sum(r["correct"] for r in records) / max(len(records), 1)
        avg_ft = sum(r["compute"]["forward_tokens"] for r in records) / max(len(records), 1)
        logger.info(f"{method_name}: accuracy={acc:.3f}, mean_forward_tokens={avg_ft:.0f}")

    # Build summary with recovery
    baseline = "cot" if "cot" in all_records else next(iter(all_records))
    summary = summarize(all_records, baseline_key=baseline)
    save_json(out_dir / "summary.json", {
        "dataset": cfg["data"]["dataset"],
        "model":   cfg["model"]["name"],
        "n_problems": len(problems),
        "baseline": baseline,
        "methods": summary,
    })

    # Pretty print
    print("\n" + "=" * 70)
    print(f"VLRSC-Sprint-v2 Evaluation Summary  —  {cfg['data']['dataset']}")
    print("=" * 70)
    print(f"{'method':<18}{'acc':>8}{'fwd_tok':>12}{'recovery':>12}{'regress':>12}")
    for name, row in summary.items():
        rec = row.get("recovery_rate", float("nan"))
        reg = row.get("regression_rate", float("nan"))
        print(f"{name:<18}{row['accuracy']:>8.3f}{row['mean_forward_tokens']:>12.0f}"
              f"{rec:>12.3f}{reg:>12.3f}")
    print("=" * 70 + "\n")
    logger.info(f"All outputs saved to {out_dir}")


if __name__ == "__main__":
    main()
