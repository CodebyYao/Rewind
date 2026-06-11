#!/usr/bin/env bash
set -uo pipefail

# Inference-only oracle controller-noise study.
# Reuses already-trained PhysTwin/Gaussian artifacts for EXP_TAG and writes
# tagged backward videos, debug videos, trajectories, masks, and metrics.

PYTHON_BIN="${PYTHON_BIN:-python}"
ORACLE_NOISE_STDS="${ORACLE_NOISE_STDS:-0.001 0.003 0.005 0.010 0.020}"
ORACLE_NOISE_MODE="${ORACLE_NOISE_MODE:-per_point}"
CONTROL_PRED_SEED="${CONTROL_PRED_SEED:-42}"
CONTINUE_ON_ERROR="${CONTINUE_ON_ERROR:-1}"

make_noise_tag() {
  "$PYTHON_BIN" - "$1" "$ORACLE_NOISE_MODE" <<'PY'
import re
import sys

std = float(sys.argv[1])
mode = sys.argv[2]
std_tag = f"{std:.6f}".rstrip("0").rstrip(".").replace(".", "p")
tag = f"oracle_noise_std{std_tag}_{mode}"
print(re.sub(r"[^A-Za-z0-9_.-]+", "_", tag).strip("._-"))
PY
}

failed=()

for noise_std in $ORACLE_NOISE_STDS; do
  noise_tag="$(make_noise_tag "$noise_std")"
  echo "==> Oracle noise study: std=$noise_std mode=$ORACLE_NOISE_MODE tag=$noise_tag"
  if ! \
    RUN_ZERO_ORDER=0 \
    RUN_FIRST_ORDER=0 \
    RUN_GAUSSIAN_EXPORT=0 \
    RUN_GAUSSIAN_TRAIN=0 \
    RUN_COPY_GAUSSIAN=0 \
    PREDICT_CONTROLS=1 \
    CONTROL_PRED_METHOD=oracle_noise \
    CONTROL_PRED_TAG="$noise_tag" \
    ORACLE_NOISE_STD="$noise_std" \
    ORACLE_NOISE_MODE="$ORACLE_NOISE_MODE" \
    CONTROL_PRED_SEED="$CONTROL_PRED_SEED" \
    PYTHON_BIN="$PYTHON_BIN" \
    bash run_all_cases_pipeline.sh; then
    failed+=("$noise_tag")
    if [[ "$CONTINUE_ON_ERROR" != "1" ]]; then
      exit 1
    fi
  fi
done

if [[ "${#failed[@]}" -gt 0 ]]; then
  echo "Oracle noise study failed for: ${failed[*]}"
  exit 1
fi

echo "Oracle noise study complete."
