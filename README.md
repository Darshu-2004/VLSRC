# VLRSC-Sprint-v2

A minimal, reproducible implementation of **Verifier-guided Latent Reasoning with
Self-Correction** — built as a 3–4 day sprint from scratch.

## What this does

Given an LLM (e.g. Qwen2.5-1.5B-Instruct) and a trained hidden-state verifier,
this repo implements five inference methods on GSM8K / MATH-500 / HumanEval:

1. **CoT** — single sampled chain-of-thought (baseline)
2. **Self-Consistency (k=10)** — majority vote over k CoT samples (baseline)
3. **VLRSC-BoN** — best-of-N CoT samples, rescored by the verifier
4. **VLRSC-Grad** — single CoT with *pre-answer continuous-thought gradient correction*
   `h ← h + α·∇V(h) + σ·ε`  (our research contribution)
5. **VLRSC-Full** — BoN + Grad stacked (our headline method)

All methods report **accuracy**, **mean forward tokens** (compute proxy), and
(vs. CoT baseline) **recovery rate** (wrong→right) and **regression rate**
(right→wrong).

## Quick start

See [`RUN_GUIDE.md`](RUN_GUIDE.md) — written for the GPU operator. TL;DR:

```bash
pip install -r requirements.txt
bash scripts/run_train.sh          # bootstrap verifier from Phase-1 checkpoint
bash scripts/run_eval.sh           # GSM8K + HumanEval evaluation
```

## Directory

```
vlrsc_sprint_v2/
├── configs/             # YAML configs (Hydra-style)
├── vlrsc/               # Library
│   ├── models.py        # HF causal LM wrapper with KV + continuous-thought injection
│   ├── verifier.py      # PRM architectures + trainer + checkpoint loader
│   ├── latent_loop.py   # Gradient-based latent correction (the core algorithm)
│   ├── inference.py     # CoT / SC / BoN / VLRSC methods
│   ├── data.py          # GSM8K / MATH-500 / HumanEval loaders + prompts
│   ├── eval.py          # Metrics, recovery rate, summary
│   └── utils.py         # Answer extraction, code harness, seeding
├── scripts/
│   ├── 01_extract_states.py
│   ├── 02_train_verifier.py
│   ├── 03_run_eval.py
│   ├── run_train.sh
│   └── run_eval.sh
├── tests/test_smoke.py  # CPU-only sanity tests (no model download)
└── RUN_GUIDE.md
```

## Design choices (why these, why not more)

- **Bootstrap the verifier from the Phase-1 checkpoint** (AUROC 0.77 on MATH).
  Training new verifiers works, but the sprint timeline prioritizes empirical
  results; the existing checkpoint is production-grade.
- **Coconut-style single continuous thought** for latent correction. Full
  recurrence or SMC particles was deliberately descoped — complexity risk > gain
  in 3 days.
- **Gradient correction on the prompt's last hidden state**, not on mid-stream
  states, to avoid fragile KV-cache surgery.
- **Trust-region clip** on the refined thought: drift ≤ 0.25·‖h₀‖. Prevents
  the refined thought from landing in a region where the LM's downstream
  attention is meaningless.
- **Correct recovery rate**: wrong→right, not "backtracked problems that were
  already labeled correct" (the bug in the lite repo).
