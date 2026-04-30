#!/usr/bin/env bash
# End-to-end evaluation script for VLRSC-Sprint-v2.
#
# Runs the three target experiments:
#   1. GSM8K: CoT vs Self-Consistency vs VLRSC-{BoN, Grad, Full}
#   2. MATH-500 subset (optional; set RUN_MATH=1)
#   3. HumanEval: CoT + VLRSC methods with pass@1 + recovery rate
#
# Expects verifier checkpoint at outputs/checkpoints/verifier.pt
# (produced by scripts/run_train.sh).
set -euo pipefail

cd "$(dirname "$0")/.."

VERIFIER="${VERIFIER:-outputs/checkpoints/verifier.pt}"
RUN_GSM8K="${RUN_GSM8K:-1}"
RUN_MATH="${RUN_MATH:-0}"
RUN_HE="${RUN_HE:-1}"
METHODS="${METHODS:-cot,sc,vlrsc_bon,vlrsc_grad,vlrsc_full}"

if [[ ! -f "$VERIFIER" ]]; then
  echo "[ERROR] Verifier not found at $VERIFIER — run scripts/run_train.sh first."
  exit 1
fi

mkdir -p outputs/logs

if [[ "$RUN_GSM8K" == "1" ]]; then
  echo "=== Experiment 1: GSM8K ==="
  python scripts/03_run_eval.py \
      --config configs/gsm8k.yaml \
      --methods "$METHODS" \
      --verifier-ckpt "$VERIFIER" \
      2>&1 | tee outputs/logs/eval_gsm8k.log
fi

if [[ "$RUN_MATH" == "1" ]]; then
  echo "=== Experiment 2: MATH-500 ==="
  python scripts/03_run_eval.py \
      --config configs/math500.yaml \
      --methods "$METHODS" \
      --verifier-ckpt "$VERIFIER" \
      2>&1 | tee outputs/logs/eval_math500.log
fi

if [[ "$RUN_HE" == "1" ]]; then
  echo "=== Experiment 3: HumanEval (code pass@1 + recovery) ==="
  # HumanEval doesn't use SC in the typical sense; use pass@k via bon instead.
  python scripts/03_run_eval.py \
      --config configs/humaneval.yaml \
      --methods "cot,vlrsc_bon,vlrsc_grad,vlrsc_full" \
      --verifier-ckpt "$VERIFIER" \
      2>&1 | tee outputs/logs/eval_humaneval.log
fi

echo "[OK] All evaluations complete. See outputs/<dataset>/<timestamp>/summary.json"
