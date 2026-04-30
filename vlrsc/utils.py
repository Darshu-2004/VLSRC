"""Utilities: seeding, answer extraction, compute tracking, code sandbox.

All small, pure functions — kept here to keep other modules short.
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import random
import re
import signal
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch


# ═══════════════════════════════════════════════════════════════════════════
# Determinism
# ═══════════════════════════════════════════════════════════════════════════

def seed_all(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Keep cuDNN fast; full determinism not required for sprint eval.


# ═══════════════════════════════════════════════════════════════════════════
# Math answer extraction (GSM8K + MATH)
# ═══════════════════════════════════════════════════════════════════════════

_GSM8K_ANS_RE = re.compile(r"####\s*([\-\d\.\,/]+)")
_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?(?:/\d+)?")

def extract_gsm8k_answer(text: str) -> Optional[str]:
    """Extract final numeric answer from a GSM8K-style solution.

    Priority: '#### X' pattern -> 'answer is X' -> last number in text.
    """
    if text is None:
        return None
    m = _GSM8K_ANS_RE.search(text)
    if m:
        return m.group(1).replace(",", "").strip().rstrip(".")
    m = re.search(r"(?:answer|result)\s*(?:is|=|:)\s*([\-\d\.\,/]+)", text, re.I)
    if m:
        return m.group(1).replace(",", "").strip().rstrip(".")
    nums = _NUM_RE.findall(text.replace(",", ""))
    return nums[-1] if nums else None


def extract_math_answer(text: str) -> Optional[str]:
    """Extract final answer from MATH-style solution.

    Looks for \\boxed{...}, then 'answer is', then last number.
    """
    if text is None:
        return None
    # \boxed{...} with balanced braces
    m = re.search(r"\\boxed\s*\{", text)
    if m:
        start = m.end()
        depth = 1
        i = start
        while i < len(text) and depth > 0:
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            i += 1
        if depth == 0:
            return text[start : i - 1].strip()
    m = re.search(r"(?:answer|result)\s*(?:is|=|:)\s*([^\n\.]+)", text, re.I)
    if m:
        return m.group(1).strip()
    nums = _NUM_RE.findall(text.replace(",", ""))
    return nums[-1] if nums else None


def numeric_equal(a: Optional[str], b: Optional[str], tol: float = 1e-4) -> bool:
    """Robust numeric equality for GSM8K/MATH short numeric answers."""
    if a is None or b is None:
        return False
    def _to_float(s: str) -> Optional[float]:
        s = s.strip().replace(" ", "").replace("$", "").replace("%", "")
        # Fractions a/b
        if "/" in s and s.count("/") == 1:
            try:
                num, den = s.split("/")
                return float(num) / float(den)
            except Exception:
                return None
        try:
            return float(s)
        except Exception:
            return None
    fa, fb = _to_float(a), _to_float(b)
    if fa is None or fb is None:
        return a.strip() == b.strip()
    return math.isclose(fa, fb, rel_tol=tol, abs_tol=tol)


# ═══════════════════════════════════════════════════════════════════════════
# Compute tracking — coarse FLOP estimate for fair method comparison
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class ComputeMeter:
    """Tracks the number of model forward tokens consumed by a method.

    We count 'forward tokens' = sum of sequence lengths processed in forward
    passes. This is the dominant cost term for autoregressive decoding and
    is comparable across CoT / SC / BoN / VLRSC.
    """
    forward_tokens: int = 0
    prompt_tokens: int = 0
    gen_tokens: int = 0
    verifier_calls: int = 0
    grad_updates: int = 0

    def add_generation(self, prompt_len: int, gen_len: int) -> None:
        self.prompt_tokens += prompt_len
        self.gen_tokens += gen_len
        self.forward_tokens += prompt_len + gen_len

    def add_verifier(self, n: int = 1) -> None:
        self.verifier_calls += n

    def add_grad_step(self, n: int = 1) -> None:
        self.grad_updates += n

    def as_dict(self) -> Dict[str, int]:
        return {
            "forward_tokens": self.forward_tokens,
            "prompt_tokens": self.prompt_tokens,
            "gen_tokens": self.gen_tokens,
            "verifier_calls": self.verifier_calls,
            "grad_updates": self.grad_updates,
        }


# ═══════════════════════════════════════════════════════════════════════════
# HumanEval / MBPP code sandbox
# ═══════════════════════════════════════════════════════════════════════════

def _run_code_in_subprocess(code: str, timeout_s: float) -> Tuple[bool, str]:
    """Execute `code` in a subprocess with a timeout. Returns (passed, msg)."""
    def _target(q: mp.Queue, src: str) -> None:  # pragma: no cover (subprocess)
        try:
            exec_globals: Dict[str, Any] = {"__name__": "__main__"}
            exec(src, exec_globals)
            q.put(("ok", ""))
        except Exception as e:
            q.put(("err", f"{type(e).__name__}: {e}"))

    ctx = mp.get_context("fork") if sys.platform != "win32" else mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_target, args=(q, code))
    p.start()
    p.join(timeout_s)
    if p.is_alive():
        p.terminate()
        p.join(1.0)
        if p.is_alive():
            p.kill()
        return False, "timeout"
    if q.empty():
        return False, "no_result"
    status, msg = q.get_nowait()
    return (status == "ok"), msg


def run_humaneval_test(program: str, test: str, entry_point: str,
                       timeout_s: float = 5.0) -> Tuple[bool, str]:
    """Run a HumanEval candidate: exec program, then run `check(entry_point)`.

    Args:
        program: the candidate solution source
        test: HumanEval 'test' field (defines `check(candidate)`)
        entry_point: function name produced by the solution
        timeout_s: wall timeout
    """
    src = (
        program
        + "\n\n"
        + test
        + f"\n\ncheck({entry_point})\n"
    )
    return _run_code_in_subprocess(src, timeout_s)


# ═══════════════════════════════════════════════════════════════════════════
# Small I/O helpers
# ═══════════════════════════════════════════════════════════════════════════

def save_json(path: os.PathLike, obj: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        json.dump(obj, f, indent=2, default=str)


def load_json(path: os.PathLike) -> Any:
    with open(path) as f:
        return json.load(f)


def save_jsonl(path: os.PathLike, rows: Iterable[Dict]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")


def load_yaml(path: os.PathLike) -> Dict:
    import yaml
    p = Path(path)
    with open(p) as f:
        cfg = yaml.safe_load(f)
    # Handle `defaults: default.yaml` chain (one level deep).
    if isinstance(cfg, dict) and "defaults" in cfg:
        base_name = cfg.pop("defaults")
        base_path = p.parent / base_name
        base = load_yaml(base_path)
        cfg = _deep_merge(base, cfg)
    return cfg


def _deep_merge(a: Dict, b: Dict) -> Dict:
    out = dict(a)
    for k, v in b.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out
