#!/usr/bin/env python3
"""Extract hidden states for verifier training.

Input:
    - A dataset (GSM8K or MATH-500)
    - A base model

Procedure:
    For each problem:
      1. Generate N solutions (sampled, temperature 0.8).
      2. For each solution, extract mean-pooled hidden state and final state.
      3. Judge correctness with the dataset's ground truth.
      4. Save {mean_state, final_state, is_correct, id, sample_idx}.

Output:
    outputs/hidden_states/<dataset>_<split>.pt
        a list of dicts as described above.

This gives us ~N × P labelled hidden states for PRM training.
Phase-1 data is already available in ../vlrsc_lite; this script is for the
sprint's independent retraining path.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path
from typing import List

import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from vlrsc.data import load_dataset_by_name, build_prompt
from vlrsc.models import LM
from vlrsc.utils import (
    extract_gsm8k_answer,
    extract_math_answer,
    numeric_equal,
    save_json,
    seed_all,
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("extract_states")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="gsm8k", choices=["gsm8k", "math500"])
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--max-problems", type=int, default=200)
    ap.add_argument("--num-samples", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    seed_all(args.seed)

    out_dir = Path("outputs/hidden_states")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out) if args.out else out_dir / f"{args.dataset}_train.pt"

    lm = LM(name=args.model, dtype=args.dtype)
    problems = load_dataset_by_name(args.dataset, max_problems=args.max_problems,
                                    split="train" if args.dataset == "gsm8k" else "test")

    extract_fn = extract_gsm8k_answer if args.dataset == "gsm8k" else extract_math_answer

    all_samples: List[dict] = []
    n_correct = 0
    n_total = 0

    for p_idx, p in enumerate(tqdm(problems, desc="problems")):
        prompt = build_prompt(args.dataset, lm.tokenizer, p.question)
        completions = lm.generate(
            prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            do_sample=True,
            num_return_sequences=args.num_samples,
        )
        for s_idx, sol in enumerate(completions):
            pred = extract_fn(sol)
            is_correct = numeric_equal(pred, p.gold_answer) if pred else False
            try:
                hs = lm.extract_step_hidden_states(prompt, sol, layer_index=-1)
            except Exception as e:
                logger.warning(f"Extract failed for {p.id} sample {s_idx}: {e}")
                continue
            all_samples.append({
                "problem_idx":   p_idx,
                "sample_idx":    s_idx,
                "id":            p.id,
                "is_correct":    bool(is_correct),
                "mean_state":    hs["mean_state"],
                "final_state":   hs["final_state"],
                "step_states":   hs["step_states"],
                "num_steps":     hs["step_states"].shape[0],
                "prediction":    pred,
                "gold":          p.gold_answer,
            })
            n_total += 1
            n_correct += int(is_correct)

        if (p_idx + 1) % 20 == 0:
            logger.info(f"[{p_idx + 1}/{len(problems)}] acc so far = {n_correct}/{n_total} = "
                        f"{n_correct / max(n_total, 1):.3f}")

    logger.info(f"Saving {len(all_samples)} samples to {out_path}")
    torch.save(all_samples, out_path)

    summary = {
        "n_problems":   len(problems),
        "n_samples":    n_total,
        "n_correct":    n_correct,
        "accuracy":     n_correct / max(n_total, 1),
        "model":        args.model,
        "dataset":      args.dataset,
        "temperature":  args.temperature,
        "num_samples":  args.num_samples,
        "out_path":     str(out_path),
    }
    save_json(out_path.with_suffix(".summary.json"), summary)
    logger.info(f"Summary: {summary}")


if __name__ == "__main__":
    main()
