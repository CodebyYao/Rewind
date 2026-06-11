#!/usr/bin/env bash
set -uo pipefail

BASE_PATH="${BASE_PATH:-./data/different_types}"
PYTHON_BIN="${PYTHON_BIN:-python}"
MATCHA_ENV="${MATCHA_ENV:-matcha}"
MATCHA_CUDA_HOME="${MATCHA_CUDA_HOME:-/root/miniconda3/envs/${MATCHA_ENV}}"
MATCHA_ROOT="${MATCHA_ROOT:-./MAtCha}"
MATCHA_OUTPUT_ROOT="${MATCHA_OUTPUT_ROOT:-./matcha_output}"
EXP_TAG="${EXP_TAG:-split50_50}"
SPLIT_RATIO="${SPLIT_RATIO:-0.5}"
MATCHA_TAG="${MATCHA_TAG:-${EXP_TAG}_phystwinpm}"
MATCHA_VIEWS="${MATCHA_VIEWS:-0 1 2}"
MATCHA_IMAGE_IDX="${MATCHA_IMAGE_IDX:-0 1 2}"
MATCHA_TETRA_DOWNSAMPLE_RATIO="${MATCHA_TETRA_DOWNSAMPLE_RATIO:-0.5}"
MATCHA_MASK_DILATE="${MATCHA_MASK_DILATE:-3}"
MATCHA_MASK_BACKGROUND="${MATCHA_MASK_BACKGROUND:-0 0 0}"
MATCHA_CROP_TO_MASK="${MATCHA_CROP_TO_MASK:-1}"
MATCHA_CROP_PADDING="${MATCHA_CROP_PADDING:-48}"
MATCHA_DEPTH_SCALE="${MATCHA_DEPTH_SCALE:-0.001}"
MATCHA_OBJECT_BBOX_MARGIN="${MATCHA_OBJECT_BBOX_MARGIN:-0.05}"
MATCHA_ALIGNMENT_CONFIG="${MATCHA_ALIGNMENT_CONFIG:-phystwin_masked}"
MATCHA_FREE_GAUSSIANS_CONFIG="${MATCHA_FREE_GAUSSIANS_CONFIG:-default}"
MATCHA_TETRA_CONFIG="${MATCHA_TETRA_CONFIG:-default}"
MATCHA_DENSE_REGUL="${MATCHA_DENSE_REGUL:-default}"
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
  matcha_output_dir="${MATCHA_OUTPUT_ROOT}_${MATCHA_TAG}/${case_name}"
  mast3r_scene_dir="${matcha_output_dir}/mast3r_sfm"
  free_gaussians_dir="${matcha_output_dir}/free_gaussians"
  tetra_meshes_dir="${matcha_output_dir}/tetra_meshes"
  echo "==> $case_name frame_len=$frame_len train_start=$train_start"

  # shellcheck disable=SC2206
  view_args=($MATCHA_VIEWS)
  # shellcheck disable=SC2206
  bg_args=($MATCHA_MASK_BACKGROUND)
  export_args=()
  if [[ "$MATCHA_CROP_TO_MASK" == "1" ]]; then
    export_args+=(--crop_to_mask --crop_padding "$MATCHA_CROP_PADDING")
  fi

  run_cmd "$PYTHON_BIN" export_matcha_phystwin_pointmaps.py \
    --base_path "$BASE_PATH" \
    --case_name "$case_name" \
    --frame_idx "$train_start" \
    --output_path "$mast3r_scene_dir" \
    --views "${view_args[@]}" \
    --mask_dilate "$MATCHA_MASK_DILATE" \
    --mask_background "${bg_args[@]}" \
    --depth_scale "$MATCHA_DEPTH_SCALE" \
    --object_bbox_margin "$MATCHA_OBJECT_BBOX_MARGIN" \
    "${export_args[@]}" || fail_case "$case_name" "PhysTwin pointmap export"
  if [[ "$DRY_RUN" != "1" ]]; then
    rm -f "${mast3r_scene_dir}/sparse/0/points3D.ply"
    rm -rf "$free_gaussians_dir"
    rm -rf "$tetra_meshes_dir"
  fi

  if [[ "$DRY_RUN" != "1" && "$SKIP_MATCHA_EXTENSION_CHECK" != "1" ]]; then
    CUDA_HOME="$MATCHA_CUDA_HOME" \
    PATH="$MATCHA_CUDA_HOME/bin:$PATH" \
    LD_LIBRARY_PATH="$MATCHA_CUDA_HOME/lib:$MATCHA_CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}" \
    conda run -n "$MATCHA_ENV" python -c "import diff_surfel_rasterization, simple_knn, tetranerf" \
      || fail_case "$case_name" "matcha env missing compiled extensions"
  fi

  # shellcheck disable=SC2206
  image_idx_args=($MATCHA_IMAGE_IDX)
  run_cmd env \
    "CUDA_HOME=$MATCHA_CUDA_HOME" \
    "PATH=$MATCHA_CUDA_HOME/bin:$PATH" \
    "LD_LIBRARY_PATH=$MATCHA_CUDA_HOME/lib:$MATCHA_CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}" \
    conda run -n "$MATCHA_ENV" bash -lc \
    "cd '$MATCHA_ROOT' && python train.py -s '$(realpath -m "$mast3r_scene_dir")' -o '$(realpath -m "$matcha_output_dir")' --sfm_config posed --image_idx ${image_idx_args[*]} --alignment_config '$MATCHA_ALIGNMENT_CONFIG' --free_gaussians_config '$MATCHA_FREE_GAUSSIANS_CONFIG' --tetra_config '$MATCHA_TETRA_CONFIG' --tetra_downsample_ratio '$MATCHA_TETRA_DOWNSAMPLE_RATIO' --alignment_only" \
    || fail_case "$case_name" "MAtCha chart alignment"
  if [[ "$DRY_RUN" != "1" && ! -f "${mast3r_scene_dir}/charts_data.npz" ]]; then
    fail_case "$case_name" "MAtCha chart alignment did not produce charts_data.npz"
  fi

  run_cmd env \
    "CUDA_HOME=$MATCHA_CUDA_HOME" \
    "PATH=$MATCHA_CUDA_HOME/bin:$PATH" \
    "LD_LIBRARY_PATH=$MATCHA_CUDA_HOME/lib:$MATCHA_CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}" \
    conda run -n "$MATCHA_ENV" bash -lc \
    "cd '$MATCHA_ROOT' && python train.py -s '$(realpath -m "$mast3r_scene_dir")' -o '$(realpath -m "$matcha_output_dir")' --sfm_config posed --image_idx ${image_idx_args[*]} --alignment_config '$MATCHA_ALIGNMENT_CONFIG' --free_gaussians_config '$MATCHA_FREE_GAUSSIANS_CONFIG' --tetra_config '$MATCHA_TETRA_CONFIG' --tetra_downsample_ratio '$MATCHA_TETRA_DOWNSAMPLE_RATIO' --dense_regul '$MATCHA_DENSE_REGUL' --refinement_only" \
    || fail_case "$case_name" "MAtCha free Gaussian refinement"
  if [[ "$DRY_RUN" != "1" && ! -d "${free_gaussians_dir}/point_cloud" ]]; then
    fail_case "$case_name" "MAtCha refinement did not produce free_gaussians/point_cloud"
  fi

  run_cmd env \
    "CUDA_HOME=$MATCHA_CUDA_HOME" \
    "PATH=$MATCHA_CUDA_HOME/bin:$PATH" \
    "LD_LIBRARY_PATH=$MATCHA_CUDA_HOME/lib:$MATCHA_CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}" \
    conda run -n "$MATCHA_ENV" bash -lc \
    "cd '$MATCHA_ROOT' && python train.py -s '$(realpath -m "$mast3r_scene_dir")' -o '$(realpath -m "$matcha_output_dir")' --sfm_config posed --image_idx ${image_idx_args[*]} --alignment_config '$MATCHA_ALIGNMENT_CONFIG' --free_gaussians_config '$MATCHA_FREE_GAUSSIANS_CONFIG' --tetra_config '$MATCHA_TETRA_CONFIG' --tetra_downsample_ratio '$MATCHA_TETRA_DOWNSAMPLE_RATIO' --mesh_only" \
    || fail_case "$case_name" "MAtCha mesh extraction"

  run_cmd "$PYTHON_BIN" - "$case_name" "$train_start" "$mast3r_scene_dir" "$matcha_output_dir" <<'PY' || fail_case "$case_name" "MAtCha mesh manifest"
import glob
import json
import os
import sys
case_name, train_start, data_dir, output_dir = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
meshes = sorted(glob.glob(os.path.join(output_dir, "**", "tetra_mesh_binary_search_*.ply"), recursive=True))
if not meshes:
    raise FileNotFoundError(f"No tetra_mesh_binary_search_*.ply found under {output_dir}.")
manifest = {
    "case_name": case_name,
    "frame_idx": train_start,
    "matcha_data_dir": data_dir,
    "matcha_output_dir": output_dir,
    "mesh_path": meshes[-1],
    "all_mesh_candidates": meshes,
    "pointmap_source": "phystwin_depth",
}
with open(os.path.join(output_dir, "mesh_manifest.json"), "w") as f:
    json.dump(manifest, f, indent=2)
    f.write("\n")
print(os.path.join(output_dir, "mesh_manifest.json"))
PY

  echo "done: $case_name -> ${matcha_output_dir}/mesh_manifest.json"
done
