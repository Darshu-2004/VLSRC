"""Latent loop: gradient-based correction of a continuous thought.

Core operation:
    h_{k+1} = h_k + alpha * grad_h V(h_k) + sigma * eps,   eps ~ N(0, I)

Where V is the verifier's probability score (sigmoid) in [0,1]. The gradient
ascends V while noise provides re-exploration. One "continuous thought" is
produced and injected as inputs_embeds at position prompt_len. This is
Coconut-shaped — it preserves the prompt's full KV cache and lets the model
decode normally after the injection.

Design choices (high-confidence, research-grounded):
    - Operate in float32 on a *float32-cast view* of h_last for stable autograd
      even when the base model is bf16/fp16. The refined thought is cast back.
    - L2-normalize the gradient per sample (config.project_grad) to avoid
      explosion — the magnitude of dV/dh scales with the verifier's head norm.
    - Use small alpha (≈0.1) and K∈{1..4}. Documented as hyperparameters.
    - Apply Polyak-like trust region: || h_k - h_0 ||_2 <= trust_radius * ||h_0||.
      This keeps the refined thought in a neighborhood where the LM's embedding
      layer assumptions (LayerNorm expected statistics) still roughly hold.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn

logger = logging.getLogger("vlrsc.latent_loop")


@dataclass
class GradCorrectConfig:
    grad_steps: int = 3            # K
    alpha: float = 0.10            # step size
    noise_std: float = 0.01        # sigma
    num_thoughts: int = 1          # number of continuous-thought positions
    project_grad: bool = True      # L2-normalize gradient
    trust_radius: float = 0.25     # fraction of ||h_0|| allowed to drift
    record_trace: bool = True      # keep per-step verifier scores


@dataclass
class GradCorrectTrace:
    """Diagnostic record of one gradient-correction call."""
    initial_score: float
    final_score: float
    scores_per_step: List[float]
    drift_norm: float              # ||h_final - h_0||
    initial_norm: float            # ||h_0||
    clipped: bool                  # whether trust region activated


def gradient_correct_thought(
    h_last: torch.Tensor,                 # (B, 1, H) or (B, H) -- prompt's last hidden state
    verifier: nn.Module,
    cfg: GradCorrectConfig = GradCorrectConfig(),
) -> Tuple[torch.Tensor, GradCorrectTrace]:
    """Produce a gradient-refined continuous thought from the prompt's last state.

    Returns:
        thought_embed: (B, num_thoughts, H) in float32. Cast to model dtype by caller.
        trace:         per-call diagnostic record (uses the *mean* score across the batch).
    """
    was_three_d = (h_last.dim() == 3)
    if was_three_d:
        h0 = h_last[:, -1, :].detach().float()   # (B, H)
    else:
        h0 = h_last.detach().float()

    initial_norm = float(h0.norm(dim=-1).mean().item())
    verifier = verifier.to(h0.device)
    # Freeze verifier params so gradients are only w.r.t. h.
    for p in verifier.parameters():
        p.requires_grad_(False)
    verifier.eval()

    h = h0.clone()
    scores_per_step: List[float] = []

    # Record initial score.
    with torch.no_grad():
        s_init = verifier.score(h).detach()
    init_score = float(s_init.mean().item())
    scores_per_step.append(init_score)

    clipped = False
    for k in range(cfg.grad_steps):
        h_req = h.clone().detach().requires_grad_(True)
        s = verifier.score(h_req)                              # (B,)
        # We maximize s; grad of s w.r.t. h is the ascent direction.
        grad = torch.autograd.grad(s.sum(), h_req,
                                   retain_graph=False,
                                   create_graph=False)[0]      # (B, H)
        if cfg.project_grad:
            grad_norm = grad.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            grad = grad / grad_norm

        noise = torch.randn_like(h) * cfg.noise_std
        h_new = (h + cfg.alpha * grad + noise).detach()

        # Trust-region clip: pull back toward h0 if drift exceeds limit.
        drift = h_new - h0
        drift_norm = drift.norm(dim=-1, keepdim=True)
        radius = cfg.trust_radius * h0.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        too_far = drift_norm > radius
        if bool(too_far.any()):
            clipped = True
            scale = torch.where(too_far, radius / drift_norm.clamp_min(1e-8),
                                torch.ones_like(drift_norm))
            h_new = h0 + drift * scale
        h = h_new

        with torch.no_grad():
            s_k = verifier.score(h).detach()
        scores_per_step.append(float(s_k.mean().item()))

    drift_final = float((h - h0).norm(dim=-1).mean().item())
    thought = h.unsqueeze(1)                                    # (B, 1, H)
    if cfg.num_thoughts > 1:
        thought = thought.expand(-1, cfg.num_thoughts, -1).contiguous()

    trace = GradCorrectTrace(
        initial_score=init_score,
        final_score=scores_per_step[-1],
        scores_per_step=scores_per_step,
        drift_norm=drift_final,
        initial_norm=initial_norm,
        clipped=clipped,
    )
    return thought, trace
