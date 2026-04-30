#!/usr/bin/env python3
"""Train (or reuse) a verifier on extracted hidden states.

Two common paths:
    A) Fast bootstrap: reuse Phase-1 checkpoint
       --pretrained ../vlrsc_lite/outputs/checkpoints_math_full/verifier_best.pt
       (verifies by running .score on random tensors; prints AUROC if val data given)

    B) Fresh train on new extraction:
       --data outputs/hidden_states/gsm8k_train.pt --arch residual_mlp

The trainer uses mean-pooled solution hidden states (the Phase-1 convention),
so the resulting verifier is drop-in compatible with BoN rescoring and
gradient correction code paths.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, random_split

sys.path.insert(0, str(Path(__file__).parent.parent))

from vlrsc.verifier import (
    VerifierTrainer,
    build_verifier,
    compute_auroc,
    compute_ece,
    load_verifier_checkpoint,
)
from vlrsc.utils import save_json, seed_all

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("train_verifier")


class HiddenStateDataset(Dataset):
    """Wraps a list of samples from 01_extract_states.py (or phase-1 dumps).

    Uses mean_state by default. Falls back to final_state if mean is absent.
    """

    def __init__(self, samples, mode: str = "mean"):
        self.samples = samples
        self.mode = mode

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        s = self.samples[i]
        if self.mode == "mean" and "mean_state" in s:
            h = s["mean_state"]
        elif self.mode == "final" and "final_state" in s:
            h = s["final_state"]
        else:
            # Phase-1 lite format fallback
            h = s.get("mean_hidden_state", s.get("final_hidden_state"))
        h = torch.as_tensor(h).float()
        if h.dim() > 1:
            h = h.flatten(0, -2).mean(dim=0)  # fallback pool
        y = float(s["is_correct"])
        return h, torch.tensor(y, dtype=torch.float32)


def load_samples_any(path: Path):
    """Load samples from either sprint-v2 format or phase-1 lite chunks."""
    if path.is_dir():
        all_samples = []
        for f in sorted(path.glob("hidden_states_*.pt")):
            chunk = torch.load(f, map_location="cpu", weights_only=False)
            all_samples.extend(chunk)
        return all_samples
    return torch.load(path, map_location="cpu", weights_only=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=False, default=None,
                    help="Path to .pt file or directory of hidden-state chunks")
    ap.add_argument("--pretrained", required=False, default=None,
                    help="If set, load this checkpoint and skip training")
    ap.add_argument("--arch", default="residual_mlp",
                    choices=["linear", "mlp", "residual_mlp"])
    ap.add_argument("--hidden-dim", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.15)
    ap.add_argument("--mode", default="mean", choices=["mean", "final"])
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="outputs/checkpoints/verifier.pt")
    args = ap.parse_args()

    seed_all(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Path A: reuse pretrained
    if args.pretrained:
        ckpt_path = Path(args.pretrained)
        v, meta = load_verifier_checkpoint(ckpt_path, device=device)
        logger.info(f"Loaded pretrained verifier from {ckpt_path}")
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        # Re-save in sprint-v2 format for downstream consistency.
        torch.save({
            "arch":         meta.get("arch", args.arch),
            "input_dim":    int(meta.get("input_dim", 1536)),
            "hidden_dim":   int(meta.get("hidden_dim", args.hidden_dim)),
            "dropout":      float(meta.get("dropout", args.dropout)),
            "model_state_dict": v.state_dict(),
            "auroc":        float(meta.get("auroc", float("nan"))),
            "source":       "pretrained",
            "original":     str(ckpt_path),
        }, out_path)
        logger.info(f"Re-saved at {out_path}")
        return

    # Path B: train from scratch on extracted hidden states
    if args.data is None:
        raise SystemExit("Either --pretrained or --data is required.")
    data_path = Path(args.data)
    samples = load_samples_any(data_path)
    n = len(samples)
    if n == 0:
        raise SystemExit(f"No samples found in {data_path}")
    input_dim = torch.as_tensor(samples[0].get("mean_state", samples[0].get("final_state"))).shape[-1]
    logger.info(f"Loaded {n} samples; input_dim={input_dim}")

    # Train/val split by PROBLEM_ID to avoid sample-level leakage.
    from collections import defaultdict
    buckets = defaultdict(list)
    for s in samples:
        pid = s.get("problem_idx", s.get("id", None))
        buckets[pid].append(s)
    pids = list(buckets.keys())
    rng = np.random.RandomState(args.seed)
    rng.shuffle(pids)
    n_val = max(1, int(len(pids) * args.val_frac))
    val_pids = set(pids[:n_val])
    train_samples = [s for pid, ss in buckets.items() if pid not in val_pids for s in ss]
    val_samples   = [s for pid, ss in buckets.items() if pid in val_pids     for s in ss]
    logger.info(f"Split: train={len(train_samples)} val={len(val_samples)} "
                f"(problems={len(pids) - len(val_pids)}/{len(val_pids)})")

    train_ds = HiddenStateDataset(train_samples, mode=args.mode)
    val_ds   = HiddenStateDataset(val_samples, mode=args.mode)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False)

    # Class balance -> pos_weight
    y_train = torch.tensor([train_ds[i][1].item() for i in range(len(train_ds))])
    pos = float(y_train.mean().item())
    pos_weight = None
    if 0.0 < pos < 1.0:
        pos_weight = (1.0 - pos) / pos
        logger.info(f"Positive rate = {pos:.3f}; pos_weight = {pos_weight:.3f}")

    verifier = build_verifier(args.arch, input_dim=int(input_dim),
                              hidden_dim=args.hidden_dim, dropout=args.dropout)
    trainer = VerifierTrainer(
        verifier, lr=args.lr, weight_decay=args.weight_decay,
        epochs=args.epochs, pos_weight=pos_weight, device=device,
    )

    best_auroc = 0.0
    history = []
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        tr = trainer.train_epoch(train_loader)
        val = trainer.evaluate(val_loader)
        history.append({"epoch": epoch, "train": tr, "val": val})
        logger.info(f"Epoch {epoch:02d}/{args.epochs}: "
                    f"train_loss={tr['loss']:.4f} train_acc={tr['acc']:.3f} | "
                    f"val_auroc={val['auroc']:.4f} val_ece={val['ece']:.3f} val_acc={val['acc']:.3f}")
        if val["auroc"] > best_auroc:
            best_auroc = val["auroc"]
            torch.save({
                "arch":         args.arch,
                "input_dim":    int(input_dim),
                "hidden_dim":   args.hidden_dim,
                "dropout":      args.dropout,
                "model_state_dict": verifier.state_dict(),
                "auroc":        float(best_auroc),
                "val":          val,
                "epoch":        epoch,
                "config":       vars(args),
            }, out_path)
            logger.info(f"  ↑ new best AUROC {best_auroc:.4f} → saved to {out_path}")

    save_json(out_path.with_suffix(".history.json"),
              {"history": history, "best_auroc": best_auroc, "args": vars(args)})
    logger.info(f"Training done. Best val AUROC = {best_auroc:.4f}")


if __name__ == "__main__":
    main()
