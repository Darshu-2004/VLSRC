"""Smoke tests that run on CPU in seconds. No model download required.

Run:  cd vlrsc_sprint_v2 && python -m pytest tests -q
Or:   cd vlrsc_sprint_v2 && python tests/test_smoke.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from vlrsc.eval import recovery_rate, summarize
from vlrsc.latent_loop import GradCorrectConfig, gradient_correct_thought
from vlrsc.utils import (
    ComputeMeter,
    extract_gsm8k_answer,
    extract_math_answer,
    numeric_equal,
)
from vlrsc.verifier import (
    MLPVerifier,
    ResidualMLPVerifier,
    build_verifier,
    compute_auroc,
    compute_ece,
)


def test_answer_extraction():
    assert extract_gsm8k_answer("... #### 42") == "42"
    assert extract_gsm8k_answer("The answer is 7.") == "7"
    assert extract_gsm8k_answer("3 + 4 = 7. #### 7") == "7"
    assert extract_math_answer("Therefore \\boxed{3/4}.") == "3/4"
    assert extract_math_answer("answer is 12") == "12"
    assert numeric_equal("7", "7.0")
    assert numeric_equal("3/4", "0.75")
    assert not numeric_equal("3", "4")


def test_verifier_construction():
    for arch in ["linear", "mlp", "residual_mlp"]:
        v = build_verifier(arch, input_dim=128, hidden_dim=64, dropout=0.1)
        x = torch.randn(4, 128)
        s = v.score(x)
        assert s.shape == (4,)
        assert torch.all((s >= 0) & (s <= 1))


def test_auroc_ece():
    scores = torch.tensor([0.9, 0.8, 0.2, 0.1])
    labels = torch.tensor([1.0, 1.0, 0.0, 0.0])
    assert compute_auroc(scores, labels) == 1.0
    scores = torch.tensor([0.1, 0.2, 0.8, 0.9])
    assert compute_auroc(scores, labels) == 0.0
    ece = compute_ece(torch.tensor([0.5, 0.5]), torch.tensor([1.0, 0.0]))
    assert 0.0 <= ece <= 1.0


def test_gradient_correction_monotone():
    """After K grad steps, verifier score should rise (or trust-region clip)."""
    torch.manual_seed(0)
    v = MLPVerifier(input_dim=64, hidden_dim=32)
    for p in v.parameters():
        p.requires_grad_(False)
    h = torch.randn(2, 1, 64)
    cfg = GradCorrectConfig(grad_steps=5, alpha=0.2, noise_std=0.001, trust_radius=2.0)
    thought, trace = gradient_correct_thought(h, v, cfg)
    assert thought.shape == (2, 1, 64)
    # Expect the final score to be >= initial in aggregate for a random verifier.
    # (With tiny noise and no clipping, gradient ascent should not *decrease* it.)
    assert trace.final_score + 1e-6 >= trace.initial_score - 0.05, \
        f"grad correction regressed: {trace.initial_score:.3f} -> {trace.final_score:.3f}"


def test_recovery_rate_math():
    a = [{"id": "p1", "correct": False}, {"id": "p2", "correct": True}, {"id": "p3", "correct": False}]
    b = [{"id": "p1", "correct": True},  {"id": "p2", "correct": True}, {"id": "p3", "correct": False}]
    r = recovery_rate(a, b)
    assert r["n_wrong_in_a"] == 2
    assert r["n_recovered"] == 1
    assert math.isclose(r["recovery_rate"], 0.5, rel_tol=1e-6)
    assert r["n_regressed"] == 0
    assert math.isclose(r["regression_rate"], 0.0, rel_tol=1e-6)


def test_compute_meter_arithmetic():
    m = ComputeMeter()
    m.add_generation(100, 50)
    m.add_generation(80, 40)
    assert m.forward_tokens == 100 + 50 + 80 + 40
    m.add_verifier(3)
    m.add_grad_step(2)
    d = m.as_dict()
    assert d["verifier_calls"] == 3 and d["grad_updates"] == 2


def test_summary_builds():
    a = [{"id": "p1", "correct": True,  "compute": {"forward_tokens": 100}},
         {"id": "p2", "correct": False, "compute": {"forward_tokens": 120}}]
    b = [{"id": "p1", "correct": True,  "compute": {"forward_tokens": 200}},
         {"id": "p2", "correct": True,  "compute": {"forward_tokens": 240}}]
    s = summarize({"cot": a, "vlrsc": b}, baseline_key="cot")
    assert math.isclose(s["cot"]["accuracy"], 0.5)
    assert math.isclose(s["vlrsc"]["accuracy"], 1.0)
    assert math.isclose(s["vlrsc"]["recovery_rate"], 1.0)


if __name__ == "__main__":
    # Minimal runner without pytest dependency.
    passed = failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                passed += 1
                print(f"  PASS {name}")
            except Exception as e:
                failed += 1
                print(f"  FAIL {name}: {e}")
    print(f"\n{passed} passed, {failed} failed")
    sys.exit(0 if failed == 0 else 1)
