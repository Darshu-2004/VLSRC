"""Inference methods: CoT, Self-Consistency, Best-of-N, VLRSC variants.

Every method returns a `MethodResult` with:
    - prediction (str): model's raw answer text for the task
    - samples (List[str]): all generated completions (for audit / SC debugging)
    - compute (ComputeMeter): FLOP proxy, populated by the method
    - extras (dict): method-specific diagnostics (scores, trace, etc.)
"""
from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from .latent_loop import GradCorrectConfig, gradient_correct_thought
from .models import LM, EncodedPrefix
from .utils import ComputeMeter

logger = logging.getLogger("vlrsc.inference")


# ═══════════════════════════════════════════════════════════════════════════
# Result schema
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class MethodResult:
    method: str
    prediction: str
    samples: List[str] = field(default_factory=list)
    compute: ComputeMeter = field(default_factory=ComputeMeter)
    extras: Dict[str, Any] = field(default_factory=dict)


# ═══════════════════════════════════════════════════════════════════════════
# Shared generation primitives
# ═══════════════════════════════════════════════════════════════════════════

def _clip_solution(solution: str, stop_markers: Optional[List[str]]) -> str:
    if not stop_markers:
        return solution
    cut = len(solution)
    for m in stop_markers:
        idx = solution.find(m)
        if idx >= 0:
            cut = min(cut, idx + len(m))
    return solution[:cut]


# ═══════════════════════════════════════════════════════════════════════════
# Method 1: Chain-of-Thought (greedy / single-sample)
# ═══════════════════════════════════════════════════════════════════════════

def run_cot(
    lm: LM,
    prompt: str,
    answer_extractor: Callable[[str], Optional[str]],
    max_new_tokens: int = 512,
    temperature: float = 0.7,
    top_p: float = 0.95,
    do_sample: bool = True,
    stop_strings: Optional[List[str]] = None,
) -> MethodResult:
    compute = ComputeMeter()
    completions = lm.generate(
        prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        do_sample=do_sample,
        num_return_sequences=1,
        stop_strings=stop_strings,
    )
    sol = completions[0]
    prompt_len = len(lm.tokenizer(prompt).input_ids)
    gen_len = len(lm.tokenizer(sol).input_ids)
    compute.add_generation(prompt_len, gen_len)
    pred = answer_extractor(sol) or ""
    return MethodResult(method="cot", prediction=pred, samples=[sol], compute=compute,
                        extras={"raw": sol})


# ═══════════════════════════════════════════════════════════════════════════
# Method 2: Self-Consistency (majority vote over k samples)
# ═══════════════════════════════════════════════════════════════════════════

def run_self_consistency(
    lm: LM,
    prompt: str,
    answer_extractor: Callable[[str], Optional[str]],
    answer_eq: Callable[[str, str], bool],
    k: int = 10,
    max_new_tokens: int = 512,
    temperature: float = 0.7,
    top_p: float = 0.95,
    stop_strings: Optional[List[str]] = None,
) -> MethodResult:
    compute = ComputeMeter()
    # Batched sampling where the model permits; transformers already batches
    # num_return_sequences samples in one forward-gen call.
    completions = lm.generate(
        prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        do_sample=True,
        num_return_sequences=k,
        stop_strings=stop_strings,
    )
    prompt_len = len(lm.tokenizer(prompt).input_ids)
    for c in completions:
        gen_len = len(lm.tokenizer(c).input_ids)
        compute.add_generation(prompt_len, gen_len)

    answers = [answer_extractor(c) or "" for c in completions]
    # Majority vote with numeric equivalence.
    best_answer, best_count = _majority_vote(answers, answer_eq)
    return MethodResult(
        method=f"sc@{k}",
        prediction=best_answer,
        samples=completions,
        compute=compute,
        extras={"answers": answers, "vote_counts": best_count},
    )


def _majority_vote(answers: List[str],
                   eq_fn: Callable[[str, str], bool]) -> Tuple[str, Dict[str, int]]:
    """Cluster answers by equivalence, return the majority cluster's representative."""
    clusters: List[List[str]] = []
    for a in answers:
        if not a:
            continue
        placed = False
        for c in clusters:
            if eq_fn(a, c[0]):
                c.append(a)
                placed = True
                break
        if not placed:
            clusters.append([a])
    if not clusters:
        return "", {}
    clusters.sort(key=len, reverse=True)
    repr_counts = {c[0]: len(c) for c in clusters}
    return clusters[0][0], repr_counts


# ═══════════════════════════════════════════════════════════════════════════
# Method 3: Best-of-N with verifier rescoring (VLRSC-BoN)
# ═══════════════════════════════════════════════════════════════════════════

def run_best_of_n(
    lm: LM,
    verifier: nn.Module,
    prompt: str,
    answer_extractor: Callable[[str], Optional[str]],
    k: int = 8,
    max_new_tokens: int = 512,
    temperature: float = 0.8,
    top_p: float = 0.95,
    stop_strings: Optional[List[str]] = None,
    use_mean_state: bool = True,
) -> MethodResult:
    """Generate k samples; score each with verifier on *mean-pooled* solution
    hidden states (matches the distribution the Phase-1 verifier was trained on).
    """
    compute = ComputeMeter()
    completions = lm.generate(
        prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        do_sample=True,
        num_return_sequences=k,
        stop_strings=stop_strings,
    )
    prompt_len = len(lm.tokenizer(prompt).input_ids)
    for c in completions:
        gen_len = len(lm.tokenizer(c).input_ids)
        compute.add_generation(prompt_len, gen_len)

    scores: List[float] = []
    for c in completions:
        # Re-forward to get hidden states. Second pass — expensive but simple.
        hs = lm.extract_step_hidden_states(prompt, c, layer_index=-1)
        state = hs["mean_state"] if use_mean_state else hs["final_state"]
        state = state.unsqueeze(0).to(next(verifier.parameters()).device).float()
        with torch.no_grad():
            s = float(verifier.score(state).item())
        scores.append(s)
        compute.add_verifier(1)
        compute.add_generation(prompt_len + lm.tokenizer(c, return_tensors="pt").input_ids.shape[1] - prompt_len,
                               0)  # extract pass counted once

    best_idx = int(torch.tensor(scores).argmax().item())
    pred = answer_extractor(completions[best_idx]) or ""
    return MethodResult(
        method=f"vlrsc_bon@{k}",
        prediction=pred,
        samples=completions,
        compute=compute,
        extras={"scores": scores, "best_idx": best_idx, "chosen": completions[best_idx]},
    )


# ═══════════════════════════════════════════════════════════════════════════
# Method 4: VLRSC-Grad (continuous-thought gradient correction, single rollout)
# ═══════════════════════════════════════════════════════════════════════════

def run_vlrsc_grad(
    lm: LM,
    verifier: nn.Module,
    prompt: str,
    answer_extractor: Callable[[str], Optional[str]],
    grad_cfg: GradCorrectConfig = GradCorrectConfig(),
    max_new_tokens: int = 512,
    temperature: float = 0.7,
    top_p: float = 0.95,
    do_sample: bool = True,
    stop_strings: Optional[List[str]] = None,
) -> MethodResult:
    """VLRSC gradient path:
        1) encode prompt (KV + last-hidden),
        2) apply K gradient steps on the last hidden state under verifier,
        3) inject as a continuous thought and decode normally.
    """
    compute = ComputeMeter()
    prefix = lm.encode_prefix(prompt)
    compute.add_generation(prefix.prompt_len, 0)

    thought, trace = gradient_correct_thought(prefix.h_last, verifier, grad_cfg)
    compute.add_verifier(grad_cfg.grad_steps + 1)
    compute.add_grad_step(grad_cfg.grad_steps)

    text, n_new = lm.continue_from_thought(
        prefix,
        thought_embed=thought,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        do_sample=do_sample,
        stop_strings=stop_strings,
    )
    compute.add_generation(0, n_new + thought.shape[1])

    pred = answer_extractor(text) or ""
    return MethodResult(
        method="vlrsc_grad",
        prediction=pred,
        samples=[text],
        compute=compute,
        extras={
            "trace_initial_score": trace.initial_score,
            "trace_final_score":   trace.final_score,
            "trace_scores":        trace.scores_per_step,
            "trace_drift":         trace.drift_norm,
            "trace_initial_norm":  trace.initial_norm,
            "trust_region_clipped": trace.clipped,
            "raw": text,
        },
    )


# ═══════════════════════════════════════════════════════════════════════════
# Method 5: VLRSC-Full (BoN + gradient correction on best sample)
# ═══════════════════════════════════════════════════════════════════════════

def run_vlrsc_full(
    lm: LM,
    verifier: nn.Module,
    prompt: str,
    answer_extractor: Callable[[str], Optional[str]],
    answer_eq: Callable[[str, str], bool],
    k: int = 8,
    grad_cfg: GradCorrectConfig = GradCorrectConfig(),
    max_new_tokens: int = 512,
    temperature: float = 0.8,
    top_p: float = 0.95,
    stop_strings: Optional[List[str]] = None,
) -> MethodResult:
    """Stack: BoN verifier rescoring + gradient-correction rollout; pick max-score.

    We generate k regular samples, plus 1 gradient-corrected sample, and let the
    verifier choose among the k+1 finals.
    """
    bon = run_best_of_n(lm, verifier, prompt, answer_extractor, k=k,
                        max_new_tokens=max_new_tokens, temperature=temperature,
                        top_p=top_p, stop_strings=stop_strings)
    grad = run_vlrsc_grad(lm, verifier, prompt, answer_extractor,
                          grad_cfg=grad_cfg, max_new_tokens=max_new_tokens,
                          temperature=temperature, top_p=top_p,
                          do_sample=True, stop_strings=stop_strings)

    # Score the grad sample too on the same (mean-state) distribution.
    hs = lm.extract_step_hidden_states(prompt, grad.samples[0], layer_index=-1)
    state = hs["mean_state"].unsqueeze(0).to(next(verifier.parameters()).device).float()
    with torch.no_grad():
        grad_score = float(verifier.score(state).item())

    bon_scores = bon.extras["scores"]
    all_samples = bon.samples + grad.samples
    all_scores = list(bon_scores) + [grad_score]
    best_idx = int(torch.tensor(all_scores).argmax().item())
    pred = answer_extractor(all_samples[best_idx]) or ""

    # Combine compute
    combined = ComputeMeter()
    for c in (bon.compute, grad.compute):
        combined.forward_tokens += c.forward_tokens
        combined.prompt_tokens  += c.prompt_tokens
        combined.gen_tokens     += c.gen_tokens
        combined.verifier_calls += c.verifier_calls
        combined.grad_updates   += c.grad_updates
    combined.add_verifier(1)  # scoring grad sample

    return MethodResult(
        method=f"vlrsc_full@{k}",
        prediction=pred,
        samples=all_samples,
        compute=combined,
        extras={
            "scores":    all_scores,
            "best_idx":  best_idx,
            "chosen":    all_samples[best_idx],
            "grad_score": grad_score,
            "grad_trace_initial": grad.extras["trace_initial_score"],
            "grad_trace_final":   grad.extras["trace_final_score"],
        },
    )
