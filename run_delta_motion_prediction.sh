#!/usr/bin/env bash
set -uo pipefail

# Inference-only delta-motion control prediction study.
# Reuses already-trained PhysTwin/Gaussian artifacts for EXP_TAG and writes
# tagged backward videos, debug videos, trajectories, masks, and metrics.

PYTHON_BIN="${PYTHON_BIN:-python}"
DELTA_METHODS="${DELTA_METHODS:-delta_constant_velocity delta_linear_fit delta_gru delta_lstm delta_transformer}"
CONTROL_PRED_EPOCHS="${CONTROL_PRED_EPOCHS:-300}"
CONTROL_PRED_CONTEXT_FRAMES="${CONTROL_PRED_CONTEXT_FRAMES:-8}"
CONTROL_PRED_HIDDEN_DIM="${CONTROL_PRED_HIDDEN_DIM:-128}"
CONTROL_PRED_NUM_LAYERS="${CONTROL_PRED_NUM_LAYERS:-2}"
CONTROL_PRED_NUM_HEADS="${CONTROL_PRED_NUM_HEADS:-4}"
CONTROL_PRED_LR="${CONTROL_PRED_LR:-0.001}"
CONTROL_PRED_DEVICE="${CONTROL_PRED_DEVICE:-auto}"
CONTROL_PRED_SEED="${CONTROL_PRED_SEED:-42}"
CONTINUE_ON_ERROR="${CONTINUE_ON_ERROR:-1}"

failed=()

for method in $DELTA_METHODS; do
  method_tag="predctrl_${method}"
  echo "==> Delta-motion prediction: method=$method tag=$method_tag"
  if ! \
    RUN_ZERO_ORDER=0 \
    RUN_FIRST_ORDER=0 \
    RUN_GAUSSIAN_EXPORT=0 \
    RUN_GAUSSIAN_TRAIN=0 \
    RUN_COPY_GAUSSIAN=0 \
    PREDICT_CONTROLS=1 \
    CONTROL_PRED_METHOD="$method" \
    CONTROL_PRED_TAG="$method_tag" \
    CONTROL_PRED_EPOCHS="$CONTROL_PRED_EPOCHS" \
    CONTROL_PRED_CONTEXT_FRAMES="$CONTROL_PRED_CONTEXT_FRAMES" \
    CONTROL_PRED_HIDDEN_DIM="$CONTROL_PRED_HIDDEN_DIM" \
    CONTROL_PRED_NUM_LAYERS="$CONTROL_PRED_NUM_LAYERS" \
    CONTROL_PRED_NUM_HEADS="$CONTROL_PRED_NUM_HEADS" \
    CONTROL_PRED_LR="$CONTROL_PRED_LR" \
    CONTROL_PRED_DEVICE="$CONTROL_PRED_DEVICE" \
    CONTROL_PRED_SEED="$CONTROL_PRED_SEED" \
    PYTHON_BIN="$PYTHON_BIN" \
    bash run_all_cases_pipeline.sh; then
    failed+=("$method")
    if [[ "$CONTINUE_ON_ERROR" != "1" ]]; then
      exit 1
    fi
  fi
done

if [[ "${#failed[@]}" -gt 0 ]]; then
  echo "Delta-motion prediction failed for: ${failed[*]}"
  exit 1
fi

echo "Delta-motion prediction study complete."
