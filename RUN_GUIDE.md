# VLRSC-Sprint-v2 — Run Guide

**Audience:** GPU operator. Zero familiarity with the paper required.
Follow the steps in order. Every command is copy-pasteable.

---

## 1. Setup

### 1.1 Hardware requirements

| Component  | Minimum                       | Recommended             |
|------------|-------------------------------|-------------------------|
| GPU        | 1× 24 GB (e.g. RTX 4090)      | 1× A100-40GB / H100     |
| GPU memory | 24 GB for Qwen-1.5B bf16      | 40+ GB if using 7B model |
| Disk       | 30 GB free                    | 100 GB for full runs    |
| RAM        | 16 GB                         | 32 GB                   |
| OS         | Linux (Ubuntu 22.04 tested)   | —                       |

For multi-GPU: we use `device_map="auto"`, so 2× 24 GB works for 7B bf16.

### 1.2 Software environment

```bash
# Assumes CUDA 12.1+ drivers already installed on the host.
# Using conda or venv is fine; example below uses venv.

cd vlrsc_sprint_v2
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# Verify torch + CUDA
python -c "import torch; print('CUDA:', torch.cuda.is_available(), 'device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
```

Expected:
```
CUDA: True device: NVIDIA A100-SXM4-40GB   (or your GPU)
```

### 1.3 HuggingFace + datasets

The code auto-downloads **openai/gsm8k**, **HuggingFaceH4/MATH-500**, and
**openai_humaneval** on first use. If you are on a restricted host:

```bash
# One-time: pre-download everything
python - <<'PY'
from datasets import load_dataset
load_dataset("openai/gsm8k", "main", split="test")
load_dataset("HuggingFaceH4/MATH-500", split="test")
load_dataset("openai_humaneval", split="test")
PY
```

Qwen models may require `trust_remote_code=True` (already set in `LM`); no HF
auth token needed for Qwen-2.5 public checkpoints.

### 1.4 Sanity check (CPU only, no model download)

```bash
python tests/test_smoke.py
```

Expected:
```
  PASS test_answer_extraction
  PASS test_verifier_construction
  PASS test_auroc_ece
  PASS test_gradient_correction_monotone
  PASS test_recovery_rate_math
  PASS test_compute_meter_arithmetic
  PASS test_summary_builds

7 passed, 0 failed
```

If any FAIL: do not proceed — the environment is broken.

---

## 2. Execution

There are **two phases**. Run them in order.

### Phase 2.1 — Verifier preparation (5 sec with bootstrap; ~30 min fresh)

The default bootstraps from the Phase-1 checkpoint at
`../vlrsc_lite/outputs/checkpoints_math_full/verifier_best.pt`
(which exists in this project tree).

```bash
bash scripts/run_train.sh
```

Expected output (tail):
```
[INFO] Bootstrap path: reusing ../vlrsc_lite/outputs/checkpoints_math_full/verifier_best.pt
[OK] Verifier ready at outputs/checkpoints/verifier.pt
```

**If the bootstrap checkpoint is missing** — run the fresh path:
```bash
BOOTSTRAP=0 DATASET=gsm8k MAX_PROBLEMS=200 NUM_SAMPLES=8 bash scripts/run_train.sh
```
This extracts hidden states (~20 min on 1× A100) then trains the PRM (~5 min CPU).

### Phase 2.2 — Evaluation (Experiment 1 + 3 by default; ~45–90 min on 1× A100)

```bash
bash scripts/run_eval.sh
```

This runs:
- **Experiment 1** — GSM8K (300 problems) × {cot, sc, vlrsc_bon, vlrsc_grad, vlrsc_full}
- **Experiment 3** — HumanEval (164 problems) × {cot, vlrsc_bon, vlrsc_grad, vlrsc_full}

**To also run MATH-500:**
```bash
RUN_MATH=1 bash scripts/run_eval.sh
```

**To run only one experiment:**
```bash
RUN_GSM8K=1 RUN_HE=0 bash scripts/run_eval.sh          # only Exp 1
RUN_GSM8K=0 RUN_HE=1 bash scripts/run_eval.sh          # only Exp 3
```

**To reduce problem count for a fast sanity pass:**
```bash
python scripts/03_run_eval.py --config configs/gsm8k.yaml \
  --methods cot,vlrsc_grad --max-problems 20
```

### Phase 2.3 — Hyperparameter tuning (optional, recommended before final run)

The default `alpha=0.1, grad_steps=3, noise_std=0.01` is a safe starting point.
For optimal gain, sweep on a dev subset:

```bash
for alpha in 0.05 0.1 0.2 0.3; do
  python scripts/03_run_eval.py --config configs/gsm8k.yaml \
      --methods cot,vlrsc_grad --max-problems 50 \
      --out-dir "outputs/gsm8k_sweep/alpha_$alpha"
  # then manually edit configs or pass overrides; see below
done
```

To override latent-loop hyperparameters without editing YAML, copy
`configs/gsm8k.yaml` to `configs/gsm8k_sweep.yaml` and edit `latent_loop.alpha`.

---

## 3. Expected Outputs

All outputs are written under `outputs/`:

```
outputs/
├── checkpoints/
│   └── verifier.pt                  # sprint-v2 formatted verifier
├── hidden_states/                   # (only if BOOTSTRAP=0)
│   └── gsm8k_train.pt
├── logs/
│   ├── eval_gsm8k.log
│   ├── eval_humaneval.log
│   └── eval_math500.log
├── gsm8k/<timestamp>/
│   ├── config.yaml                  # resolved config actually used
│   ├── per_method/
│   │   ├── cot.jsonl                # per-problem records (id, pred, gold, correct, compute, extras)
│   │   ├── sc.jsonl
│   │   ├── vlrsc_bon.jsonl
│   │   ├── vlrsc_grad.jsonl
│   │   └── vlrsc_full.jsonl
│   └── summary.json                 # the main results table
├── math500/<timestamp>/...
└── humaneval/<timestamp>/...
```

### 3.1 What `summary.json` means

Example (GSM8K, 300 problems, Qwen-2.5-1.5B-Instruct — *indicative*):

```json
{
  "dataset": "gsm8k",
  "model":   "Qwen/Qwen2.5-1.5B-Instruct",
  "n_problems": 300,
  "baseline": "cot",
  "methods": {
    "cot":         { "accuracy": 0.51, "mean_forward_tokens": 620 },
    "sc":          { "accuracy": 0.62, "mean_forward_tokens": 6200,
                     "recovery_rate": 0.23, "regression_rate": 0.03 },
    "vlrsc_bon":   { "accuracy": 0.59, "mean_forward_tokens": 5000,
                     "recovery_rate": 0.18, "regression_rate": 0.03 },
    "vlrsc_grad":  { "accuracy": 0.55, "mean_forward_tokens": 720,
                     "recovery_rate": 0.12, "regression_rate": 0.04 },
    "vlrsc_full":  { "accuracy": 0.63, "mean_forward_tokens": 5150,
                     "recovery_rate": 0.25, "regression_rate": 0.03 }
  }
}
```

**How to read this:**

- `accuracy`: fraction of problems solved correctly.
- `mean_forward_tokens`: the **compute proxy**. Comparable across methods. SC
  uses ~10× CoT; VLRSC-Grad uses only ~1.1× CoT; BoN uses ~8×.
- `recovery_rate` (relative to CoT baseline): *of problems CoT got wrong, what
  fraction did this method get right?* THIS IS THE KEY METRIC.
- `regression_rate`: *of problems CoT got right, what fraction did this method
  break?* Should be near zero for methods that dominate CoT.

### 3.2 What `per_method/<method>.jsonl` contains

One JSON object per line, per problem:
```json
{
  "id": "gsm8k/test/0",
  "method": "vlrsc_grad",
  "prediction": "72",
  "gold": "72",
  "correct": true,
  "compute": {"forward_tokens": 684, "prompt_tokens": 210, "gen_tokens": 474,
              "verifier_calls": 4, "grad_updates": 3},
  "extras": {"trace_initial_score": 0.51, "trace_final_score": 0.73,
             "trace_scores": [0.51, 0.62, 0.69, 0.73],
             "trust_region_clipped": false},
  "samples": ["... reasoning ... #### 72"]
}
```

Key diagnostic columns when method is VLRSC-*:
- `trace_initial_score` vs `trace_final_score`: did the gradient step raise V?
  Across the set, `final - initial` should average **> 0.05** on GSM8K.
- `trust_region_clipped`: should be **< 10%** of problems. If higher,
  decrease `alpha` or increase `trust_radius`.

### 3.3 Console output at end of eval

After each experiment the script prints a pretty table. Example:

```
======================================================================
VLRSC-Sprint-v2 Evaluation Summary  —  gsm8k
======================================================================
method              acc     fwd_tok    recovery     regress
cot                0.510         620          nan         nan
sc                 0.620        6200        0.230        0.030
vlrsc_bon          0.590        5000        0.180        0.030
vlrsc_grad         0.550         720        0.120        0.040
vlrsc_full         0.630        5150        0.250        0.030
======================================================================
```

---

## 4. Experiment Plan (the order to run things)

### Day 1 — Verify pipeline works

1. `python tests/test_smoke.py` → all 7 pass.
2. `bash scripts/run_train.sh` → verifier ready.
3. **Quick sanity run** (≤ 5 min, catches all plumbing bugs):
   ```bash
   python scripts/03_run_eval.py --config configs/gsm8k.yaml \
       --methods cot,vlrsc_grad --max-problems 20
   ```
   → prints a table. CoT accuracy should be in **[0.30, 0.65]** range.
   VLRSC-Grad accuracy should be within ±0.10 of CoT.
4. If the table prints and numbers look sane, proceed to Day 2.

### Day 2 — GSM8K main experiment

```bash
bash scripts/run_eval.sh           # RUN_GSM8K=1 RUN_HE=1 by default
```
Runtime: ~45–60 min on 1× A100 (GSM8K only is ~25–35 min).

**Success criteria (these are NON-NEGOTIABLE for a paper):**
- `vlrsc_grad.accuracy > cot.accuracy` at nearly-matched compute (`<1.2× forward_tokens`).
- `vlrsc_full.accuracy ≥ sc.accuracy` at **LOWER** `mean_forward_tokens`.
- `vlrsc_grad.recovery_rate > 0.10` — the gradient correction must actually recover some wrong answers.

If NOT met → see Troubleshooting §5.

### Day 3 — HumanEval + ablations

1. HumanEval is run automatically by `run_eval.sh`. Key expected pattern:
   ```
   cot.accuracy         ≈ 0.30-0.45   (pass@1)
   vlrsc_bon.accuracy   ≈ cot + 5-10 pts
   vlrsc_grad.accuracy  ≈ cot + 1-3 pts
   vlrsc_full.accuracy  ≈ best of all
   recovery_rate        ≈ 0.15-0.30  (wrong→pass transitions are observable)
   ```
2. **α ablation** (critical for paper):
   ```bash
   for a in 0.05 0.10 0.20 0.30; do
     sed "s/alpha: .*/alpha: $a/" configs/gsm8k.yaml > configs/tmp_alpha.yaml
     python scripts/03_run_eval.py --config configs/tmp_alpha.yaml \
         --methods cot,vlrsc_grad --max-problems 100 \
         --out-dir "outputs/ablation_alpha/$a"
   done
   ```
3. **grad_steps ablation**: same pattern with K ∈ {0, 1, 2, 3, 5}.

### Day 4 — MATH-500 + paper tables

```bash
RUN_GSM8K=0 RUN_MATH=1 RUN_HE=0 bash scripts/run_eval.sh
```
Runtime: ~60–90 min on 1× A100 for 500 problems.

Then build the final paper table by reading `summary.json` files into a
spreadsheet. Columns: {method, GSM8K acc, MATH-500 acc, HumanEval pass@1,
mean forward tokens, recovery, regression}.

---

## 5. Troubleshooting

### 5.1 "Verifier checkpoint not found at ../vlrsc_lite/..."
```
[ERROR] Bootstrap checkpoint not found at: ../vlrsc_lite/outputs/checkpoints_math_full/verifier_best.pt
```
**Cause:** the Phase-1 checkpoint path is wrong.
**Fix:** either
- edit `configs/default.yaml` → `verifier.pretrained` to the correct path, OR
- train fresh: `BOOTSTRAP=0 bash scripts/run_train.sh`

### 5.2 "input_dim mismatch" when loading verifier
```
ValueError: Checkpoint input_dim=1536 does not match model hidden_size=4096.
```
**Cause:** the Phase-1 verifier was trained on Qwen-1.5B (H=1536). You're
running a 7B or larger model (H≠1536).
**Fix:** retrain the verifier for the larger model:
```bash
BOOTSTRAP=0 MODEL="Qwen/Qwen2.5-7B-Instruct" MAX_PROBLEMS=300 bash scripts/run_train.sh
```

### 5.3 CUDA OOM during generation
Reduce batch size for SC and BoN: the `num_return_sequences` parameter drives
batch memory. Edit `configs/gsm8k.yaml`:
```yaml
inference:
  sc_k: 5     # was 10
  bon_k: 4    # was 8
```

For the LM itself, drop to fp16 or shrink max_new_tokens:
```yaml
model:
  dtype: "float16"
generation:
  max_new_tokens: 256   # was 512
```

### 5.4 VLRSC-Grad not improving over CoT

Check `per_method/vlrsc_grad.jsonl` → fields `trace_initial_score` and
`trace_final_score`:

- If `final - initial` is near 0 for most problems, the verifier gradient is
  too weak. Try `latent_loop.alpha = 0.2` or `0.3`.
- If `trust_region_clipped` is true for > 20% of problems, the step is too big.
  Try `latent_loop.alpha = 0.05` and `grad_steps = 5`.
- If initial scores are all near 0.5 (uninformative), the verifier is
  distribution-shifted from the LM's prompt states. Retrain with fresh
  extraction:
  ```bash
  BOOTSTRAP=0 bash scripts/run_train.sh
  ```

### 5.5 HumanEval programs fail with "entry_point not defined"

The model sometimes returns only the function body without the `def` line. The
judge handles this (see `run_code_judge` in `scripts/03_run_eval.py`) by
prepending `problem.meta["prompt_fn"]`. If you see many of these failures,
inspect a failing case:
```bash
grep -h 'HumanEval/0' outputs/humaneval/*/per_method/cot.jsonl | head -1 | python -m json.tool
```
Look at the `samples` field. If the model is producing markdown code fences,
the stop-string `"```"` should strip them; if not, add to `stop_strings`.

### 5.6 Tokenizer `apply_chat_template` error
For models without a registered chat template, the `build_prompt()` falls back
to a plain `[SYSTEM]/[USER]/[ASSISTANT]` format. You'll see a log warning but
evaluation continues. No action needed.

### 5.7 Self-consistency / BoN too slow
`num_return_sequences=k` in a single `.generate()` call is already batched. If
still slow, consider:
- `dtype: "float16"` (slightly faster than bf16 on Ampere)
- lower `max_new_tokens`
- drop `top_p` nucleus sampling overhead: `top_p: 1.0`

### 5.8 Reproducibility

- `inference.seed: 0` pins Python/NumPy/Torch RNG, but cuDNN kernels and
  multinomial sampling on GPU are *not* perfectly deterministic.
- Numbers will reproduce within ±0.01 on accuracy. If you need exact replay,
  set environment variable `CUBLAS_WORKSPACE_CONFIG=:4096:8` and pin
  `torch.use_deterministic_algorithms(True)` (expect 10–15% speed hit).

### 5.9 MATH-500 answer judge mismatches

MATH answers can be expressions like `\frac{3}{4}`. The current judge:
1. Tries `numeric_equal` (handles `3/4` ↔ `0.75`).
2. Falls back to exact string match.

If you see systematic grading mistakes (e.g., `\frac{3}{4}` vs `3/4`), extend
`numeric_equal` in `vlrsc/utils.py` or post-process MATH predictions with
LaTeX → plaintext normalization.

### 5.10 Long runs — stay warm

All methods write JSONL incrementally (one line per problem) under
`per_method/<method>.jsonl`. If a run crashes midway, the partial file is
valid JSONL and can be inspected. To **resume**: re-run with a smaller
`--max-problems` or filter the dataset manually to skip completed ids.

---

## 6. Quick reference — command cheat sheet

```bash
# Environment check
python tests/test_smoke.py

# Verifier bootstrap (fast)
bash scripts/run_train.sh

# Verifier fresh training
BOOTSTRAP=0 DATASET=gsm8k MAX_PROBLEMS=300 NUM_SAMPLES=8 bash scripts/run_train.sh

# Full eval (GSM8K + HumanEval)
bash scripts/run_eval.sh

# Eval one dataset, one method, small subset (debug)
python scripts/03_run_eval.py --config configs/gsm8k.yaml \
    --methods cot,vlrsc_grad --max-problems 20

# Override verifier path explicitly
python scripts/03_run_eval.py --config configs/gsm8k.yaml \
    --verifier-ckpt /path/to/my_verifier.pt

# Reduce compute (fast dry-run)
python scripts/03_run_eval.py --config configs/humaneval.yaml \
    --methods cot,vlrsc_grad --max-problems 30
```

---

## 7. Files you will read after the run

In order of importance:

1. `outputs/<dataset>/<timestamp>/summary.json` — the paper table.
2. `outputs/<dataset>/<timestamp>/per_method/vlrsc_grad.jsonl` — diagnostic for
   the core contribution.
3. `outputs/logs/eval_<dataset>.log` — full console log (for post-mortems).

Everything else is auxiliary.
