"""Verifier / PRM architectures + trainer + checkpoint loader.

Three compact architectures:
    - LinearProbe        (baseline)
    - MLPVerifier        (workhorse)
    - ResidualMLPVerifier (best on MATH in Phase 1)

All share:
    .score(h) -> (B,) in [0,1]          # sigmoid probability
    .forward_logits(h) -> (B,) raw      # for BCE with logits
    .forward(h) -> (B, 1) probability   # preserved for back-compat loads

Compatible with the existing Phase-1 checkpoint
(vlrsc_lite/outputs/checkpoints_math_full/verifier_best.pt):
    state_dict keys match ResidualMLPVerifier.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger("vlrsc.verifier")


# ═══════════════════════════════════════════════════════════════════════════
# Architectures (kwarg-compatible with the existing Phase 1 checkpoints)
# ═══════════════════════════════════════════════════════════════════════════

class LinearProbe(nn.Module):
    def __init__(self, input_dim: int, **_ignored):
        super().__init__()
        self.norm = nn.LayerNorm(input_dim)
        self.linear = nn.Linear(input_dim, 1)
        nn.init.xavier_uniform_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward_logits(self, h: torch.Tensor) -> torch.Tensor:
        return self.linear(self.norm(h)).squeeze(-1)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward_logits(h)).unsqueeze(-1)

    def score(self, h: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward_logits(h))


class MLPVerifier(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 256, dropout: float = 0.1, **_ignored):
        super().__init__()
        self.norm = nn.LayerNorm(input_dim)
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.head = nn.Linear(hidden_dim, 1)
        self.drop = nn.Dropout(dropout)
        self.act = nn.GELU()
        for m in [self.fc1, self.fc2, self.head]:
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)

    def forward_logits(self, h: torch.Tensor) -> torch.Tensor:
        x = self.norm(h)
        x = self.drop(self.act(self.fc1(x)))
        x = self.drop(self.act(self.fc2(x)))
        return self.head(x).squeeze(-1)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward_logits(h)).unsqueeze(-1)

    def score(self, h: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward_logits(h))


class ResidualMLPVerifier(nn.Module):
    """3-layer residual MLP. Matches the Phase-1 best checkpoint layout."""

    def __init__(self, input_dim: int, hidden_dim: int = 256, dropout: float = 0.15, **_ignored):
        super().__init__()
        self.norm = nn.LayerNorm(input_dim)
        self.proj = nn.Linear(input_dim, hidden_dim)
        self.block1 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout),
        )
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.block2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout),
        )
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, 1)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def _body(self, h: torch.Tensor) -> torch.Tensor:
        x = F.gelu(self.proj(self.norm(h)))
        x = self.ln1(x + self.block1(x))
        x = self.ln2(x + self.block2(x))
        return x

    def forward_logits(self, h: torch.Tensor) -> torch.Tensor:
        return self.head(self._body(h)).squeeze(-1)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward_logits(h)).unsqueeze(-1)

    def score(self, h: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward_logits(h))


REGISTRY = {
    "linear":       LinearProbe,
    "mlp":          MLPVerifier,
    "residual_mlp": ResidualMLPVerifier,
}


def build_verifier(arch: str, input_dim: int, **kwargs) -> nn.Module:
    if arch not in REGISTRY:
        raise ValueError(f"Unknown arch '{arch}'. Choose from {list(REGISTRY)}.")
    return REGISTRY[arch](input_dim=input_dim, **kwargs)


# ═══════════════════════════════════════════════════════════════════════════
# Checkpoint loading (supports Phase-1 `verifier_best.pt` format)
# ═══════════════════════════════════════════════════════════════════════════

def load_verifier_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
    expected_input_dim: Optional[int] = None,
) -> Tuple[nn.Module, Dict]:
    """Load a verifier checkpoint with robust dispatch.

    Handles both:
        - sprint-v2 checkpoints (arch/input_dim/hidden_dim fields present)
        - phase-1 checkpoints (same fields present in the existing .pt)
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Verifier checkpoint not found: {path}")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)

    arch = ckpt.get("arch", "residual_mlp")
    input_dim = int(ckpt.get("input_dim") or expected_input_dim)
    hidden_dim = int(ckpt.get("hidden_dim", 256))
    dropout = float(ckpt.get("dropout", 0.15))
    if expected_input_dim is not None and input_dim != expected_input_dim:
        raise ValueError(
            f"Checkpoint input_dim={input_dim} does not match model hidden_size="
            f"{expected_input_dim}. Retrain the PRM on the target model."
        )
    v = build_verifier(arch, input_dim=input_dim, hidden_dim=hidden_dim, dropout=dropout)
    state = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
    missing, unexpected = v.load_state_dict(state, strict=False)
    if missing or unexpected:
        logger.warning(
            f"Partial state_dict load. missing={missing[:3]}... unexpected={unexpected[:3]}..."
        )
    v.eval()
    v.to(device)
    auroc = ckpt.get("auroc") or ckpt.get("val_auroc") or float("nan")
    logger.info(f"Loaded verifier {path.name}: arch={arch}, H={input_dim}, AUROC={auroc}")
    return v, ckpt


# ═══════════════════════════════════════════════════════════════════════════
# Metrics
# ═══════════════════════════════════════════════════════════════════════════

def compute_auroc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    if labels.sum() == 0 or labels.sum() == len(labels):
        return 0.5
    order = torch.argsort(scores, descending=True)
    y = labels[order].float()
    n_pos = y.sum().item()
    n_neg = len(y) - n_pos
    tp = torch.cumsum(y, dim=0)
    fp = torch.cumsum(1 - y, dim=0)
    tpr = torch.cat([torch.zeros(1), tp / n_pos])
    fpr = torch.cat([torch.zeros(1), fp / n_neg])
    return float(torch.trapezoid(tpr, fpr).item())


def compute_ece(scores: torch.Tensor, labels: torch.Tensor, n_bins: int = 10) -> float:
    bounds = torch.linspace(0, 1, n_bins + 1)
    total = len(scores)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bounds[i].item(), bounds[i + 1].item()
        if i == n_bins - 1:
            mask = (scores >= lo) & (scores <= hi)
        else:
            mask = (scores >= lo) & (scores < hi)
        n = mask.sum().item()
        if n == 0:
            continue
        ece += (n / total) * abs(scores[mask].mean().item() - labels[mask].float().mean().item())
    return ece


# ═══════════════════════════════════════════════════════════════════════════
# Trainer
# ═══════════════════════════════════════════════════════════════════════════

class VerifierTrainer:
    """Minimal trainer: AdamW + cosine + BCEWithLogitsLoss + grad clip."""

    def __init__(
        self,
        verifier: nn.Module,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        epochs: int = 20,
        pos_weight: Optional[float] = None,
        device: str = "cpu",
    ):
        self.verifier = verifier.to(device)
        self.device = device
        self.optim = torch.optim.AdamW(
            [p for p in verifier.parameters() if p.requires_grad],
            lr=lr, weight_decay=weight_decay,
        )
        self.sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optim, T_max=max(epochs, 1), eta_min=lr * 0.01
        )
        if pos_weight is not None:
            self.loss = nn.BCEWithLogitsLoss(
                pos_weight=torch.tensor([pos_weight], device=device)
            )
        else:
            self.loss = nn.BCEWithLogitsLoss()

    def train_epoch(self, loader) -> Dict[str, float]:
        self.verifier.train()
        tot_loss = tot_correct = tot_n = 0
        for h, y in loader:
            h, y = h.to(self.device), y.to(self.device).float()
            self.optim.zero_grad()
            logits = self.verifier.forward_logits(h)
            loss = self.loss(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.verifier.parameters(), 1.0)
            self.optim.step()
            pred = (torch.sigmoid(logits) >= 0.5).float()
            tot_loss += loss.item() * h.size(0)
            tot_correct += (pred == y).sum().item()
            tot_n += h.size(0)
        self.sched.step()
        return {"loss": tot_loss / max(tot_n, 1), "acc": tot_correct / max(tot_n, 1)}

    @torch.no_grad()
    def evaluate(self, loader) -> Dict[str, float]:
        self.verifier.eval()
        all_s, all_y = [], []
        for h, y in loader:
            h, y = h.to(self.device), y.to(self.device).float()
            s = self.verifier.score(h)
            all_s.append(s.detach().cpu())
            all_y.append(y.detach().cpu())
        s = torch.cat(all_s); y = torch.cat(all_y)
        return {
            "auroc": compute_auroc(s, y),
            "ece":   compute_ece(s, y),
            "acc":   ((s >= 0.5).float() == y).float().mean().item(),
            "n":     int(y.numel()),
            "pos_rate": float(y.mean().item()),
        }
