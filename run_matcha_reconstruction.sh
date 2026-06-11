#!/usr/bin/env bash
set -uo pipefail

BASE_PATH="${BASE_PATH:-./data/different_types}"
PYTHON_BIN="${PYTHON_BIN:-python}"
MATCHA_ENV="${MATCHA_ENV:-matcha}"
MATCHA_CUDA_HOME="${MATCHA_CUDA_HOME:-/root/miniconda3/envs/${MATCHA_ENV}}"
MATCHA_ROOT="${MATCHA_ROOT:-./MAtCha}"
MATCHA_DATA_ROOT="${MATCHA_DATA_ROOT:-./data/matcha_data}"
MATCHA_OUTPUT_ROOT="${MATCHA_OUTPUT_ROOT:-./matcha_output}"
EXP_TAG="${EXP_TAG:-split50_50}"
SPLIT_RATIO="${SPLIT_RATIO:-0.5}"
MATCHA_TAG="${MATCHA_TAG:-${EXP_TAG}}"
MATCHA_VIEWS="${MATCHA_VIEWS:-0 1 2}"
MATCHA_IMAGE_IDX="${MATCHA_IMAGE_IDX:-0 1 2}"
MATCHA_TETRA_DOWNSAMPLE_RATIO="${MATCHA_TETRA_DOWNSAMPLE_RATIO:-0.5}"
MATCHA_EXTRA_ARGS="${MATCHA_EXTRA_ARGS:-}"
MATCHA_OBJECT_ONLY="${MATCHA_OBJECT_ONLY:-0}"
MATCHA_MASK_DILATE="${MATCHA_MASK_DILATE:-3}"
MATCHA_MASK_BACKGROUND="${MATCHA_MASK_BACKGROUND:-255 255 255}"
MATCHA_CROP_TO_MASK="${MATCHA_CROP_TO_MASK:-0}"
MATCHA_CROP_PADDING="${MATCHA_CROP_PADDING:-32}"
DRY_RUN="${DRY_RUN:-0}"
SKIP_MATCHA_EXTENSION_CHECK="${SKIP_MATCHA_EXTENSION_CHECK:-0}"

if [[ -z "${CASES:-}" ]]; then
  echo "Set CASES to one or more case names."
  exit 1
fi

run_cmd() {
  printf 'command:'
  printf ' %q' "$@"
  printf '\n'
  if [[ "$DRY_RUN" == "1" ]]; then
    return 0
  fi
  "$@"
}

fail_case() {
  local case_name="$1"
  local message="$2"
  echo "failed: $case_name: $message"
  exit 1
}

for case_name in $CASES; do
  split_info="$("$PYTHON_BIN" - "$BASE_PATH" "$case_name" "$SPLIT_RATIO" <<'PY'
import pickle
import sys
base_path, case_name, split_ratio = sys.argv[1], sys.argv[2], float(sys.argv[3])
with open(f"{base_path}/{case_name}/final_data.pkl", "rb") as f:
    data = pickle.load(f)
frame_len = int(data["object_points"].shape[0])
train_start = int(frame_len * split_ratio)
print(frame_len, train_start)
PY
)"
  read -r frame_len train_start <<< "$split_info"
  matcha_data_dir="${MATCHA_DATA_ROOT}_${MATCHA_TAG}/${case_name}"
  matcha_output_dir="${MATCHA_OUTPUT_ROOT}_${MATCHA_TAG}/${case_name}"
  echo "==> $case_name frame_len=$frame_len train_start=$train_start"

  # shellcheck disable=SC2206
  view_args=($MATCHA_VIEWS)
  export_args=()
  if [[ "$MATCHA_OBJECT_ONLY" == "1" ]]; then
    # shellcheck disable=SC2206
    bg_args=($MATCHA_MASK_BACKGROUND)
    export_args+=(--object_only --mask_dilate "$MATCHA_MASK_DILATE" --mask_background "${bg_args[@]}")
    if [[ "$MATCHA_CROP_TO_MASK" == "1" ]]; then
      export_args+=(--crop_to_mask --crop_padding "$MATCHA_CROP_PADDING")
    fi
  fi
  run_cmd "$PYTHON_BIN" export_matcha_data.py \
    --base_path "$BASE_PATH" \
    --case_name "$case_name" \
    --frame_idx "$train_start" \
    --output_path "$matcha_data_dir" \
    --views "${view_args[@]}" \
    "${export_args[@]}" || fail_case "$case_name" "MAtCha data export"

  if [[ "$DRY_RUN" != "1" ]]; then
    for required_colmap in cameras.bin images.bin points3D.bin; do
      if [[ ! -f "${matcha_data_dir}/sparse/0/${required_colmap}" ]]; then
        fail_case "$case_name" "missing exported COLMAP binary: ${matcha_data_dir}/sparse/0/${required_colmap}"
      fi
    done
    if [[ "$SKIP_MATCHA_EXTENSION_CHECK" != "1" ]]; then
      CUDA_HOME="$MATCHA_CUDA_HOME" \
      PATH="$MATCHA_CUDA_HOME/bin:$PATH" \
      LD_LIBRARY_PATH="$MATCHA_CUDA_HOME/lib:$MATCHA_CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}" \
      conda run -n "$MATCHA_ENV" python -c "import diff_surfel_rasterization, simple_knn, tetranerf" \
        || fail_case "$case_name" "matcha env missing compiled extensions; install diff-surfel-rasterization, simple-knn, and tetra-triangulation"
    fi
  fi

  # shellcheck disable=SC2206
  image_idx_args=($MATCHA_IMAGE_IDX)
  # shellcheck disable=SC2206
  extra_args=($MATCHA_EXTRA_ARGS)
  run_cmd env \
    "CUDA_HOME=$MATCHA_CUDA_HOME" \
    "PATH=$MATCHA_CUDA_HOME/bin:$PATH" \
    "LD_LIBRARY_PATH=$MATCHA_CUDA_HOME/lib:$MATCHA_CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}" \
    conda run -n "$MATCHA_ENV" bash -lc \
    "cd '$MATCHA_ROOT' && python train.py -s '$(realpath -m "$matcha_data_dir")' -o '$(realpath -m "$matcha_output_dir")' --sfm_config posed --image_idx ${image_idx_args[*]} --tetra_downsample_ratio '$MATCHA_TETRA_DOWNSAMPLE_RATIO' ${extra_args[*]}" || fail_case "$case_name" "MAtCha reconstruction command"

  run_cmd "$PYTHON_BIN" - "$case_name" "$train_start" "$matcha_data_dir" "$matcha_output_dir" <<'PY' || fail_case "$case_name" "MAtCha mesh manifest"
import glob
import json
import os
import sys
case_name, train_start, data_dir, output_dir = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
meshes = sorted(glob.glob(os.path.join(output_dir, "**", "tetra_mesh_binary_search_*.ply"), recursive=True))
if not meshes:
    raise FileNotFoundError(
        f"No tetra_mesh_binary_search_*.ply found under {output_dir}. "
        "MAtCha did not finish mesh extraction."
    )
manifest = {
    "case_name": case_name,
    "frame_idx": train_start,
    "matcha_data_dir": data_dir,
    "matcha_output_dir": output_dir,
    "mesh_path": meshes[-1],
    "all_mesh_candidates": meshes,
}
os.makedirs(output_dir, exist_ok=True)
with open(os.path.join(output_dir, "mesh_manifest.json"), "w") as f:
    json.dump(manifest, f, indent=2)
    f.write("\n")
print(os.path.join(output_dir, "mesh_manifest.json"))
PY
done
