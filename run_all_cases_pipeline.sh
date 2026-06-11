#!/usr/bin/env bash
set -uo pipefail

# Full PhysTwin batch pipeline:
#   1. compute and record the requested train/test split
#   2. zero-order CMA optimization
#   3. first-order warp training
#   4. export Gaussian Splatting input at train_start
#   5. train/render Gaussian Splatting
#   6. copy the trained Gaussian PLY into the tagged experiment train folder
#   7. run backward inference, producing tagged backward videos and metrics
#
# Usage examples:
#   bash run_all_inference.sh
#   DRY_RUN=1 bash run_all_inference.sh
#   CASES="double_stretch_zebra double_lift_zebra" bash run_all_inference.sh
#   SPLIT_RATIO=0.5 EXP_TAG=split50_50 bash run_all_inference.sh
#   RUN_SANITY=1 bash run_all_inference.sh

BASE_PATH="${BASE_PATH:-./data/different_types}"
PYTHON_BIN="${PYTHON_BIN:-python}"
LOG_DIR="${LOG_DIR:-./logs/full_pipeline}"
CONTINUE_ON_ERROR="${CONTINUE_ON_ERROR:-1}"
DRY_RUN="${DRY_RUN:-0}"
RUN_SANITY="${RUN_SANITY:-0}"
OBJECT_CONTROL="${OBJECT_CONTROL:-0}"
OBJECT_CONTROL_RATIO="${OBJECT_CONTROL_RATIO:-0.01}"
OBJECT_CONTROL_MODE="${OBJECT_CONTROL_MODE:-hard}"
OBJECT_CONTROL_ALPHA="${OBJECT_CONTROL_ALPHA:-0.2}"
OBJECT_CONTROL_SEED="${OBJECT_CONTROL_SEED:-42}"
OBJECT_CONTROL_TAG="${OBJECT_CONTROL_TAG:-}"
PREDICT_CONTROLS="${PREDICT_CONTROLS:-0}"
CONTROL_PRED_METHOD="${CONTROL_PRED_METHOD:-constant_velocity}"
CONTROL_PRED_CONTEXT_FRAMES="${CONTROL_PRED_CONTEXT_FRAMES:-8}"
CONTROL_PRED_TAG="${CONTROL_PRED_TAG:-}"
CONTROL_PRED_EPOCHS="${CONTROL_PRED_EPOCHS:-500}"
CONTROL_PRED_HIDDEN_DIM="${CONTROL_PRED_HIDDEN_DIM:-128}"
CONTROL_PRED_NUM_LAYERS="${CONTROL_PRED_NUM_LAYERS:-2}"
CONTROL_PRED_NUM_HEADS="${CONTROL_PRED_NUM_HEADS:-4}"
CONTROL_PRED_LR="${CONTROL_PRED_LR:-0.001}"
CONTROL_PRED_DEVICE="${CONTROL_PRED_DEVICE:-auto}"
CONTROL_PRED_SEED="${CONTROL_PRED_SEED:-42}"
ORACLE_NOISE_STD="${ORACLE_NOISE_STD:-0.0}"
ORACLE_NOISE_MODE="${ORACLE_NOISE_MODE:-per_point}"
SPLIT_RATIO="${SPLIT_RATIO:-0.3}"
EXP_TAG="${EXP_TAG:-}"

GS_EXP_NAME="${GS_EXP_NAME:-init=hybrid_iso=True_ldepth=0.001_lnormal=0.0_laniso_0.0_lseg=1.0}"
GS_ITERATIONS="${GS_ITERATIONS:-10000}"
GAUSSIAN_DATA_ROOT="${GAUSSIAN_DATA_ROOT:-}"
GAUSSIAN_OUTPUT_DIR="${GAUSSIAN_OUTPUT_DIR:-}"
GAUSSIAN_OUTPUT_VIDEO_DIR="${GAUSSIAN_OUTPUT_VIDEO_DIR:-}"

OPTIMIZE_MAX_ITER="${OPTIMIZE_MAX_ITER:-20}"
EXPORT_FLAGS="${EXPORT_FLAGS:---skip_upscale --skip_seg}"
BACKWARD_EVAL_FLAGS="${BACKWARD_EVAL_FLAGS:-}"

RUN_ZERO_ORDER="${RUN_ZERO_ORDER:-1}"
RUN_FIRST_ORDER="${RUN_FIRST_ORDER:-1}"
RUN_GAUSSIAN_EXPORT="${RUN_GAUSSIAN_EXPORT:-1}"
RUN_GAUSSIAN_TRAIN="${RUN_GAUSSIAN_TRAIN:-1}"
RUN_COPY_GAUSSIAN="${RUN_COPY_GAUSSIAN:-1}"
RUN_INFERENCE="${RUN_INFERENCE:-1}"
RUN_BACKWARD_EVAL="${RUN_BACKWARD_EVAL:-1}"

make_default_tag() {
  "$PYTHON_BIN" - "$SPLIT_RATIO" <<'PY'
import re
import sys

ratio = float(sys.argv[1])
train = int(round(ratio * 100))
test = int(round((1.0 - ratio) * 100))
print(re.sub(r"[^A-Za-z0-9_.-]+", "_", f"split{train}_{test}"))
PY
}

make_object_control_tag() {
  "$PYTHON_BIN" - "$OBJECT_CONTROL_RATIO" "$OBJECT_CONTROL_MODE" <<'PY'
import re
import sys

ratio = float(sys.argv[1])
mode = sys.argv[2]
percent = ratio * 100.0
if abs(percent - round(percent)) < 1e-6:
    pct = str(int(round(percent)))
else:
    pct = (f"{percent:.3f}").rstrip("0").rstrip(".").replace(".", "p")
print(re.sub(r"[^A-Za-z0-9_.-]+", "_", f"objctrl{pct}pct_{mode}"))
PY
}

sanitize_tag() {
  "$PYTHON_BIN" - "$1" <<'PY'
import re
import sys

tag = sys.argv[1].strip()
tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", tag)
tag = tag.strip("._-")
if not tag:
    raise ValueError("EXP_TAG became empty after sanitization")
print(tag)
PY
}

if [[ -z "$EXP_TAG" ]]; then
  EXP_TAG="$(make_default_tag)"
else
  EXP_TAG="$(sanitize_tag "$EXP_TAG")"
fi

INFERENCE_TAG_PARTS=("$EXP_TAG")

if [[ "$OBJECT_CONTROL" == "1" ]]; then
  if [[ -z "$OBJECT_CONTROL_TAG" ]]; then
    OBJECT_CONTROL_TAG="$(make_object_control_tag)"
  else
    OBJECT_CONTROL_TAG="$(sanitize_tag "$OBJECT_CONTROL_TAG")"
  fi
  INFERENCE_TAG_PARTS+=("$OBJECT_CONTROL_TAG")
fi

if [[ "$PREDICT_CONTROLS" == "1" ]]; then
  if [[ -z "$CONTROL_PRED_TAG" ]]; then
    CONTROL_PRED_TAG="$(sanitize_tag "predctrl_${CONTROL_PRED_METHOD}")"
  else
    CONTROL_PRED_TAG="$(sanitize_tag "$CONTROL_PRED_TAG")"
  fi
  INFERENCE_TAG_PARTS+=("$CONTROL_PRED_TAG")
fi

INFERENCE_TAG="$(IFS=_; echo "${INFERENCE_TAG_PARTS[*]}")"

GAUSSIAN_DATA_ROOT="${GAUSSIAN_DATA_ROOT:-./data/gaussian_data_${EXP_TAG}}"
GAUSSIAN_OUTPUT_DIR="${GAUSSIAN_OUTPUT_DIR:-./gaussian_output_${EXP_TAG}}"
GAUSSIAN_OUTPUT_VIDEO_DIR="${GAUSSIAN_OUTPUT_VIDEO_DIR:-./gaussian_output_video_${EXP_TAG}}"
LOG_DIR="${LOG_DIR%/}/${EXP_TAG}"

mkdir -p "$LOG_DIR"

load_cases() {
  if [[ -n "${CASES:-}" ]]; then
    # shellcheck disable=SC2206
    CASE_LIST=($CASES)
    return
  fi

  mapfile -t CASE_LIST < <("$PYTHON_BIN" - "$BASE_PATH" <<'PY'
import csv
import os
import sys

base_path = sys.argv[1]
cases = []

if os.path.exists("data_config.csv"):
    with open("data_config.csv", newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if not row:
                continue
            case = row[0].strip()
            if case and os.path.exists(os.path.join(base_path, case, "final_data.pkl")):
                cases.append(case)
else:
    for case in sorted(os.listdir(base_path)):
        if os.path.exists(os.path.join(base_path, case, "final_data.pkl")):
            cases.append(case)

for case in cases:
    print(case)
PY
  )
}

write_tagged_split() {
  local case_name="$1"
  "$PYTHON_BIN" - "$BASE_PATH" "$case_name" "$SPLIT_RATIO" "$EXP_TAG" <<'PY'
import json
import os
import pickle
import sys

base_path, case_name, split_ratio, exp_tag = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
if not 0.0 < split_ratio < 1.0:
    raise ValueError(f"SPLIT_RATIO must be in (0, 1), got {split_ratio}")
case_dir = os.path.join(base_path, case_name)
final_data_path = os.path.join(case_dir, "final_data.pkl")
split_path = os.path.join(case_dir, f"split_{exp_tag}.json")

with open(final_data_path, "rb") as f:
    data = pickle.load(f)

frame_len = int(data["object_points"].shape[0])
train_start = int(frame_len * split_ratio)
split = {
    "frame_len": frame_len,
    "train": [train_start, frame_len],
    "test": [0, train_start],
    "split_ratio": split_ratio,
    "tag": exp_tag,
}

with open(split_path, "w") as f:
    json.dump(split, f, indent=2)
    f.write("\n")

print(frame_len, train_start, frame_len)
PY
}

print_tagged_split() {
  local case_name="$1"
  "$PYTHON_BIN" - "$BASE_PATH" "$case_name" "$SPLIT_RATIO" <<'PY'
import pickle
import sys

base_path, case_name, split_ratio = sys.argv[1], sys.argv[2], float(sys.argv[3])
if not 0.0 < split_ratio < 1.0:
    raise ValueError(f"SPLIT_RATIO must be in (0, 1), got {split_ratio}")
with open(f"{base_path}/{case_name}/final_data.pkl", "rb") as f:
    data = pickle.load(f)

frame_len = int(data["object_points"].shape[0])
train_start = int(frame_len * split_ratio)
print(frame_len, train_start, frame_len)
PY
}

run_logged() {
  local log_path="$1"
  shift

  printf '  command:'
  printf ' %q' "$@"
  printf '\n'

  if [[ "$DRY_RUN" == "1" ]]; then
    return 0
  fi

  "$@" 2>&1 | tee "$log_path"
  return "${PIPESTATUS[0]}"
}

run_phase() {
  local case_name="$1"
  local phase_name="$2"
  shift 2

  run_logged "$LOG_DIR/${case_name}_${phase_name}.log" "$@"
}

check_raw_case_prereqs() {
  local case_name="$1"
  local missing=0

  for required in final_data.pkl calibrate.pkl metadata.json; do
    if [[ ! -f "$BASE_PATH/$case_name/$required" ]]; then
      echo "  missing: $BASE_PATH/$case_name/$required"
      missing=1
    fi
  done

  return "$missing"
}

fail_case() {
  local case_name="$1"
  local message="$2"
  echo "  failed: $message"
  failed+=("$case_name")
  [[ "$CONTINUE_ON_ERROR" == "1" ]] || exit 1
}

load_cases

if [[ "${#CASE_LIST[@]}" -eq 0 ]]; then
  echo "No cases found under $BASE_PATH"
  exit 1
fi

echo "Found ${#CASE_LIST[@]} case(s). Logs will be written to $LOG_DIR"
echo "Experiment tag: $EXP_TAG"
echo "Inference tag: $INFERENCE_TAG"
echo "Split ratio: $SPLIT_RATIO"
echo "Gaussian data root: $GAUSSIAN_DATA_ROOT"
echo "Gaussian output root: $GAUSSIAN_OUTPUT_DIR"
if [[ "$OBJECT_CONTROL" == "1" ]]; then
  echo "Object control: ratio=$OBJECT_CONTROL_RATIO mode=$OBJECT_CONTROL_MODE alpha=$OBJECT_CONTROL_ALPHA seed=$OBJECT_CONTROL_SEED"
fi
if [[ "$PREDICT_CONTROLS" == "1" ]]; then
  echo "Predicted controls: method=$CONTROL_PRED_METHOD context_frames=$CONTROL_PRED_CONTEXT_FRAMES tag=$CONTROL_PRED_TAG"
  echo "Control predictor train: epochs=$CONTROL_PRED_EPOCHS hidden=$CONTROL_PRED_HIDDEN_DIM layers=$CONTROL_PRED_NUM_LAYERS heads=$CONTROL_PRED_NUM_HEADS lr=$CONTROL_PRED_LR device=$CONTROL_PRED_DEVICE seed=$CONTROL_PRED_SEED"
  if [[ "$CONTROL_PRED_METHOD" == "oracle_noise" ]]; then
    echo "Oracle noise: std=$ORACLE_NOISE_STD mode=$ORACLE_NOISE_MODE seed=$CONTROL_PRED_SEED"
  fi
fi
echo

completed=()
skipped=()
failed=()

for case_name in "${CASE_LIST[@]}"; do
  echo "==> $case_name"
  case_opt_dir="experiments_optimization/${case_name}/${EXP_TAG}"
  case_exp_dir="experiments/${case_name}/${EXP_TAG}"
  case_inference_dir="experiments/${case_name}/inference"

  if ! check_raw_case_prereqs "$case_name"; then
    echo "  skip: raw case prerequisites are incomplete"
    skipped+=("$case_name")
    echo
    continue
  fi

  if [[ "$DRY_RUN" == "1" ]]; then
    if ! split_info="$(print_tagged_split "$case_name")"; then
      fail_case "$case_name" "could not read final_data.pkl to compute the tagged split"
      echo "  hint: run this from the PhysTwin Python environment, or set PYTHON_BIN=/path/to/that/python"
      echo
      continue
    fi
  else
    if ! split_info="$(write_tagged_split "$case_name")"; then
      fail_case "$case_name" "could not write split_${EXP_TAG}.json"
      echo "  hint: run this from the PhysTwin Python environment, or set PYTHON_BIN=/path/to/that/python"
      echo
      continue
    fi
  fi

  read -r frame_len train_start train_end <<< "$split_info"
  echo "  split_${EXP_TAG}.json: frame_len=$frame_len train=[$train_start,$train_end] test=[0,$train_start]"

  if [[ "$RUN_ZERO_ORDER" == "1" ]]; then
    zero_order_cmd=(
      "$PYTHON_BIN" optimize_cma.py
      --base_path "$BASE_PATH"
      --case_name "$case_name"
      --train_start "$train_start"
      --train_end "$train_end"
      --max_iter "$OPTIMIZE_MAX_ITER"
      --output_dir "$case_opt_dir"
    )
    if ! run_phase "$case_name" "zero_order" "${zero_order_cmd[@]}"; then
      fail_case "$case_name" "zero-order optimization"
      echo
      continue
    fi
  fi

  if [[ "$RUN_FIRST_ORDER" == "1" ]]; then
    first_order_cmd=(
      "$PYTHON_BIN" train_warp.py
      --base_path "$BASE_PATH"
      --case_name "$case_name"
      --train_start "$train_start"
      --train_end "$train_end"
      --output_dir "$case_exp_dir"
      --optimal_dir "$case_opt_dir"
    )
    if ! run_phase "$case_name" "first_order" "${first_order_cmd[@]}"; then
      fail_case "$case_name" "first-order warp training"
      echo
      continue
    fi
  fi

  if [[ "$RUN_GAUSSIAN_EXPORT" == "1" ]]; then
    # shellcheck disable=SC2206
    export_flag_args=($EXPORT_FLAGS)
    gaussian_export_cmd=(
      "$PYTHON_BIN" export_gaussian_data.py
      --base_path "$BASE_PATH"
      --output_path "$GAUSSIAN_DATA_ROOT"
      --case_name "$case_name"
      --frame_idx "$train_start"
      "${export_flag_args[@]}"
    )
    if ! run_phase "$case_name" "gaussian_export" "${gaussian_export_cmd[@]}"; then
      fail_case "$case_name" "Gaussian data export"
      echo
      continue
    fi
  fi

  if [[ "$RUN_GAUSSIAN_TRAIN" == "1" ]]; then
    gaussian_train_cmd=(
      env
      "PYTHON_BIN=$PYTHON_BIN"
      "SCENES=$case_name"
      "SOURCE_ROOT=$GAUSSIAN_DATA_ROOT"
      "GS_EXP_NAME=$GS_EXP_NAME"
      "GS_ITERATIONS=$GS_ITERATIONS"
      "OUTPUT_DIR=$GAUSSIAN_OUTPUT_DIR"
      "OUTPUT_VIDEO_DIR=$GAUSSIAN_OUTPUT_VIDEO_DIR"
      "SKIP_INTERP_POSES=0"
      "DRY_RUN=$DRY_RUN"
      bash gs_run.sh
    )
    if ! run_phase "$case_name" "gaussian_train" "${gaussian_train_cmd[@]}"; then
      fail_case "$case_name" "Gaussian Splatting training/rendering"
      echo
      continue
    fi
  fi

  if [[ "$RUN_COPY_GAUSSIAN" == "1" ]]; then
    gaussian_ply="${GAUSSIAN_OUTPUT_DIR}/${case_name}/${GS_EXP_NAME}/point_cloud/iteration_${GS_ITERATIONS}/point_cloud.ply"
    target_ply="${case_exp_dir}/train/gaussian_final.ply"
    if [[ "$DRY_RUN" == "1" ]]; then
      echo "  command: mkdir -p ${case_exp_dir}/train"
      echo "  command: cp $gaussian_ply $target_ply"
    else
      if [[ ! -f "$gaussian_ply" ]]; then
        fail_case "$case_name" "missing trained Gaussian PLY: $gaussian_ply"
        echo
        continue
      fi
      mkdir -p "${case_exp_dir}/train"
      cp "$gaussian_ply" "$target_ply"
    fi
  fi

  if [[ "$RUN_INFERENCE" == "1" ]]; then
    if [[ "$DRY_RUN" != "1" ]]; then
      mkdir -p "$case_inference_dir"
    else
      echo "  command: mkdir -p $case_inference_dir"
    fi

    controller_points_path=""
    if [[ "$PREDICT_CONTROLS" == "1" ]]; then
      controller_points_path="${case_inference_dir}/predicted_controls_${INFERENCE_TAG}.pkl"
      predict_controls_cmd=(
        "$PYTHON_BIN" predict_control_points.py
        --base_path "$BASE_PATH"
        --case_name "$case_name"
        --method "$CONTROL_PRED_METHOD"
        --train_start "$train_start"
        --train_end "$train_end"
        --context_frames "$CONTROL_PRED_CONTEXT_FRAMES"
        --epochs "$CONTROL_PRED_EPOCHS"
        --hidden_dim "$CONTROL_PRED_HIDDEN_DIM"
        --num_layers "$CONTROL_PRED_NUM_LAYERS"
        --num_heads "$CONTROL_PRED_NUM_HEADS"
        --lr "$CONTROL_PRED_LR"
        --device "$CONTROL_PRED_DEVICE"
        --seed "$CONTROL_PRED_SEED"
        --oracle_noise_std "$ORACLE_NOISE_STD"
        --oracle_noise_mode "$ORACLE_NOISE_MODE"
        --tag "$CONTROL_PRED_TAG"
        --output_path "$controller_points_path"
      )
      if ! run_phase "$case_name" "predict_controls_${INFERENCE_TAG}" "${predict_controls_cmd[@]}"; then
        fail_case "$case_name" "control point prediction"
        echo
        continue
      fi
    fi

    backward_cmd=(
      "$PYTHON_BIN" inference_warp.py
      --base_path "$BASE_PATH"
      --case_name "$case_name"
      --backward
      --start_frame "$train_start"
      --end_frame 0
      --train_start "$train_start"
      --train_end "$train_end"
      --experiment_dir "$case_exp_dir"
      --optimal_dir "$case_opt_dir"
      --output_dir "$case_inference_dir"
      --output_tag "$INFERENCE_TAG"
    )
    if [[ "$PREDICT_CONTROLS" == "1" ]]; then
      backward_cmd+=(
        --controller_points_path "$controller_points_path"
      )
    fi
    if [[ "$OBJECT_CONTROL" == "1" ]]; then
      backward_cmd+=(
        --object_control
        --object_control_ratio "$OBJECT_CONTROL_RATIO"
        --object_control_mode "$OBJECT_CONTROL_MODE"
        --object_control_alpha "$OBJECT_CONTROL_ALPHA"
        --object_control_seed "$OBJECT_CONTROL_SEED"
      )
    fi
    if ! run_phase "$case_name" "inference_${INFERENCE_TAG}" "${backward_cmd[@]}"; then
      fail_case "$case_name" "backward inference"
      echo
      continue
    fi

    if [[ "$RUN_BACKWARD_EVAL" == "1" ]]; then
      # shellcheck disable=SC2206
      backward_eval_flag_args=($BACKWARD_EVAL_FLAGS)
      backward_eval_cmd=(
        "$PYTHON_BIN" evaluate_backward_render.py
        --base_path "$BASE_PATH"
        --case_name "$case_name"
        --start_frame "$train_start"
        --end_frame 0
        --video_name "backward_${INFERENCE_TAG}.mp4"
        --trajectory_name "backward_${INFERENCE_TAG}.pkl"
        --mask_dir_name "backward_${INFERENCE_TAG}_masks"
        --output_name "backward_metrics_${INFERENCE_TAG}"
        "${backward_eval_flag_args[@]}"
      )
      if ! run_phase "$case_name" "evaluate_${INFERENCE_TAG}" "${backward_eval_cmd[@]}"; then
        fail_case "$case_name" "backward render evaluation"
        echo
        continue
      fi
    fi

    if [[ "$RUN_SANITY" == "1" ]]; then
      sanity_start=$((frame_len - 1))
      sanity_cmd=(
        "$PYTHON_BIN" inference_warp.py
        --base_path "$BASE_PATH"
        --case_name "$case_name"
        --backward
        --start_frame "$sanity_start"
        --end_frame "$train_start"
        --train_start "$train_start"
        --train_end "$train_end"
        --experiment_dir "$case_exp_dir"
        --optimal_dir "$case_opt_dir"
        --output_dir "$case_inference_dir"
        --output_tag "${EXP_TAG}_sanity"
      )
      if ! run_phase "$case_name" "inference_sanity" "${sanity_cmd[@]}"; then
        fail_case "$case_name" "sanity inference"
        echo
        continue
      fi
    fi
  fi

  completed+=("$case_name")
  echo
done

echo "Done."
echo "  completed: ${#completed[@]} ${completed[*]:-}"
echo "  skipped:   ${#skipped[@]} ${skipped[*]:-}"
echo "  failed:    ${#failed[@]} ${failed[*]:-}"

if [[ "${#failed[@]}" -gt 0 ]]; then
  exit 1
fi
