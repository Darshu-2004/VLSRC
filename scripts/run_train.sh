#!/usr/bin/env bash
# End-to-end training script for VLRSC-Sprint-v2.
#
# Two paths:
#   BOOTSTRAP=1  -> reuse Phase-1 verifier checkpoint (fast; default)
#   BOOTSTRAP=0  -> extract new hidden states + train fresh PRM
#
# Example:
#   bash scripts/run_train.sh                 # bootstrap with phase-1 checkpoint
#   BOOTSTRAP=0 bash scripts/run_train.sh     # full fresh extraction + training
set -euo pipefail

cd "$(dirname "$0")/.."

MODEL="${MODEL:-Qwen/Qwen2.5-1.5B-Instruct}"
DTYPE="${DTYPE:-bfloat16}"
DATASET="${DATASET:-gsm8k}"            # gsm8k or math500
MAX_PROBLEMS="${MAX_PROBLEMS:-200}"
NUM_SAMPLES="${NUM_SAMPLES:-8}"
BOOTSTRAP="${BOOTSTRAP:-1}"
OUT_CKPT="${OUT_CKPT:-outputs/checkpoints/verifier.pt}"

mkdir -p outputs/checkpoints outputs/hidden_states outputs/logs

if [[ "$BOOTSTRAP" == "1" ]]; then
  PRETRAINED="${PRETRAINED:-../vlrsc_lite/outputs/checkpoints_math_full/verifier_best.pt}"
  if [[ ! -f "$PRETRAINED" ]]; then
    echo "[ERROR] Bootstrap checkpoint not found at: $PRETRAINED"
    echo "Either set BOOTSTRAP=0 to train fresh, or point PRETRAINED to a valid .pt file."
    exit 1
  fi
  echo "[INFO] Bootstrap path: reusing $PRETRAINED"
  python scripts/02_train_verifier.py \
      --pretrained "$PRETRAINED" \
      --out "$OUT_CKPT"
  echo "[OK] Verifier ready at $OUT_CKPT"
  exit 0
fi

echo "[INFO] Fresh-train path: extracting hidden states + training PRM"
python scripts/01_extract_states.py \
    --dataset "$DATASET" \
    --model "$MODEL" \
    --dtype "$DTYPE" \
    --max-problems "$MAX_PROBLEMS" \
    --num-samples "$NUM_SAMPLES" \
    --out "outputs/hidden_states/${DATASET}_train.pt" \
    2>&1 | tee outputs/logs/extract_${DATASET}.log

python scripts/02_train_verifier.py \
    --data "outputs/hidden_states/${DATASET}_train.pt" \
    --arch residual_mlp \
    --hidden-dim 256 \
    --epochs 20 \
    --batch-size 256 \
    --out "$OUT_CKPT" \
    2>&1 | tee outputs/logs/train_verifier_${DATASET}.log

echo "[OK] Fresh verifier trained at $OUT_CKPT"
