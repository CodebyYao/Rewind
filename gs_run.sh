#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
SOURCE_ROOT="${SOURCE_ROOT:-./data/gaussian_data}"
OUTPUT_DIR="${OUTPUT_DIR:-./gaussian_output}"
OUTPUT_VIDEO_DIR="${OUTPUT_VIDEO_DIR:-./gaussian_output_video}"
EXP_NAME="${GS_EXP_NAME:-init=hybrid_iso=True_ldepth=0.001_lnormal=0.0_laniso_0.0_lseg=1.0}"
ITERATIONS="${GS_ITERATIONS:-10000}"
SKIP_INTERP_POSES="${SKIP_INTERP_POSES:-0}"
DRY_RUN="${DRY_RUN:-0}"

load_scenes() {
  if [[ -n "${SCENES:-}" ]]; then
    # shellcheck disable=SC2206
    scenes=($SCENES)
    return
  fi

  if [[ -n "${CASES:-}" ]]; then
    # shellcheck disable=SC2206
    scenes=($CASES)
    return
  fi

  mapfile -t scenes < <("$PYTHON_BIN" - <<'PY'
import csv

with open("data_config.csv", newline="", encoding="utf-8") as f:
    for row in csv.reader(f):
        if row and row[0].strip():
            print(row[0].strip())
PY
  )
}

load_scenes

if [[ "${#scenes[@]}" -eq 0 ]]; then
  echo "No Gaussian scenes selected."
  exit 1
fi

run_or_echo() {
  printf 'command:'
  printf ' %q' "$@"
  printf '\n'

  if [[ "$DRY_RUN" == "1" ]]; then
    return 0
  fi

  "$@"
}

if [[ "$SKIP_INTERP_POSES" != "1" ]]; then
  run_or_echo "$PYTHON_BIN" ./gaussian_splatting/generate_interp_poses.py \
    --root_dir "$SOURCE_ROOT" \
    --scenes "${scenes[@]}"
fi

for scene_name in "${scenes[@]}"; do
  echo "Processing Gaussian scene: $scene_name"

  run_or_echo "$PYTHON_BIN" gs_train.py \
    -s "${SOURCE_ROOT}/${scene_name}" \
    -m "${OUTPUT_DIR}/${scene_name}/${EXP_NAME}" \
    --iterations "$ITERATIONS" \
    --lambda_depth 0.001 \
    --lambda_normal 0.0 \
    --lambda_anisotropic 0.0 \
    --lambda_seg 1.0 \
    --use_masks \
    --isotropic \
    --gs_init_opt 'hybrid'

  run_or_echo "$PYTHON_BIN" gs_render.py \
    -s "${SOURCE_ROOT}/${scene_name}" \
    -m "${OUTPUT_DIR}/${scene_name}/${EXP_NAME}"

  run_or_echo "$PYTHON_BIN" gaussian_splatting/img2video.py \
    --image_folder "${OUTPUT_DIR}/${scene_name}/${EXP_NAME}/test/ours_${ITERATIONS}/renders" \
    --video_path "${OUTPUT_VIDEO_DIR}/${scene_name}/${EXP_NAME}.mp4"
done
