#!/usr/bin/env bash
set -uo pipefail

BASE_PATH="${BASE_PATH:-./data/different_types}"
PYTHON_BIN="${PYTHON_BIN:-python}"
MATCHA_ENV="${MATCHA_ENV:-matcha}"
MATCHA_CUDA_HOME="${MATCHA_CUDA_HOME:-/root/miniconda3/envs/${MATCHA_ENV}}"
MATCHA_RENDER_PYTHON_BIN="${MATCHA_RENDER_PYTHON_BIN:-$PYTHON_BIN}"
SPLIT_RATIO="${SPLIT_RATIO:-0.5}"
EXP_TAG="${EXP_TAG:-split50_50}"
GT_MATCHA_TAG="${GT_MATCHA_TAG:-${EXP_TAG}_gtmesh_matcha}"
MATCHA_PRIOR_ROOT="${MATCHA_PRIOR_ROOT:-./matcha_mesh_prior}"
MATCHA_PRIOR_TAG="${MATCHA_PRIOR_TAG:-${GT_MATCHA_TAG}_prior}"
MATCHA_PRIOR_MODE="${MATCHA_PRIOR_MODE:-dataset}"
MATCHA_PRIOR_VIEWS="${MATCHA_PRIOR_VIEWS:-0 1 2}"
MATCHA_PRIOR_MASK_DILATE="${MATCHA_PRIOR_MASK_DILATE:-3}"
MATCHA_PRIOR_BLEND_ORIGINAL="${MATCHA_PRIOR_BLEND_ORIGINAL:-0.0}"
MATCHA_DENSE_FACE_MULTIPLIER="${MATCHA_DENSE_FACE_MULTIPLIER:-8}"
MATCHA_DENSE_MAX_DISPLACEMENT="${MATCHA_DENSE_MAX_DISPLACEMENT:-0.015}"
MATCHA_DENSE_FIT_DISTANCE_THRESHOLD="${MATCHA_DENSE_FIT_DISTANCE_THRESHOLD:-0.025}"
MATCHA_DENSE_FIT_STRENGTH="${MATCHA_DENSE_FIT_STRENGTH:-0.65}"
MATCHA_DENSE_SMOOTHING_ITERATIONS="${MATCHA_DENSE_SMOOTHING_ITERATIONS:-5}"
MATCHA_DENSE_SMOOTHING_LAMBDA="${MATCHA_DENSE_SMOOTHING_LAMBDA:-0.35}"
MATCHA_DENSE_CONTACT_Z_QUANTILE="${MATCHA_DENSE_CONTACT_Z_QUANTILE:-0.08}"
MATCHA_DENSE_CONTACT_WEIGHT="${MATCHA_DENSE_CONTACT_WEIGHT:-0.15}"
MATCHA_DENSE_MIN_VISIBLE_VIEWS="${MATCHA_DENSE_MIN_VISIBLE_VIEWS:-1}"
MATCHA_VISIBLE_MAX_POINTS="${MATCHA_VISIBLE_MAX_POINTS:-9000}"
MATCHA_VISIBLE_VOXEL_SIZE="${MATCHA_VISIBLE_VOXEL_SIZE:-0.0}"
MATCHA_VISIBLE_EDGE_MULTIPLIER="${MATCHA_VISIBLE_EDGE_MULTIPLIER:-4.0}"
MATCHA_VISIBLE_MAX_EDGE_LENGTH="${MATCHA_VISIBLE_MAX_EDGE_LENGTH:-0.0}"
MATCHA_VISIBLE_MIN_COMPONENT_FACES="${MATCHA_VISIBLE_MIN_COMPONENT_FACES:-20}"
MATCHA_VISIBLE_PLANE_AXIS="${MATCHA_VISIBLE_PLANE_AXIS:-pca}"
PHYSTWIN_TRAJECTORY_TAG="${PHYSTWIN_TRAJECTORY_TAG:-${EXP_TAG}}"
MESH_KNN_K="${MESH_KNN_K:-8}"
SURFEL_BARY_LEVEL="${SURFEL_BARY_LEVEL:-2}"
SURFEL_NORMALIZED_SCALE="${SURFEL_NORMALIZED_SCALE:-0.5}"
SURFEL_OPACITY="${SURFEL_OPACITY:-0.95}"
SURFEL_MOTION_MODE="${SURFEL_MOTION_MODE:-mesh_face}"
SURFEL_NODE_K="${SURFEL_NODE_K:-8}"
SURFEL_NODE_ROTATION_K="${SURFEL_NODE_ROTATION_K:-12}"
SURFEL_INCLUDE_EDGES="${SURFEL_INCLUDE_EDGES:-0}"
SURFEL_EDGE_SCALE_MULTIPLIER="${SURFEL_EDGE_SCALE_MULTIPLIER:-0.8}"
SURFEL_EDGE_SAMPLES="${SURFEL_EDGE_SAMPLES:-1}"
SURFEL_EDGE_INSET="${SURFEL_EDGE_INSET:-0.0}"
SURFEL_SMOOTH_NORMALS="${SURFEL_SMOOTH_NORMALS:-0}"
SURFEL_OPT_ITERS="${SURFEL_OPT_ITERS:-1000}"
SURFEL_OPT_VIEWS="${SURFEL_OPT_VIEWS:-0 1 2}"
SURFEL_OPT_MASK_DILATE="${SURFEL_OPT_MASK_DILATE:-3}"
SURFEL_OPT_OPACITY="${SURFEL_OPT_OPACITY:-1}"
SURFEL_OPT_SCALE="${SURFEL_OPT_SCALE:-1}"
SURFEL_HYBRID_BASE="${SURFEL_HYBRID_BASE:-0}"
SURFEL_CLIP_TO_MESH_MASK="${SURFEL_CLIP_TO_MESH_MASK:-1}"
SURFEL_MESH_MASK_BACKEND="${SURFEL_MESH_MASK_BACKEND:-cuda}"
SURFEL_HYBRID_STRENGTH="${SURFEL_HYBRID_STRENGTH:-0.65}"
SURFEL_HYBRID_ERODE="${SURFEL_HYBRID_ERODE:-1}"
SURFEL_RENDER_FPS="${SURFEL_RENDER_FPS:-}"
BACKWARD_EVAL_FLAGS="${BACKWARD_EVAL_FLAGS:-}"
RUN_BUILD_PRIOR="${RUN_BUILD_PRIOR:-1}"
RUN_BIND="${RUN_BIND:-1}"
RUN_BUILD_SURFELS="${RUN_BUILD_SURFELS:-1}"
RUN_OPTIMIZE_SURFELS="${RUN_OPTIMIZE_SURFELS:-1}"
SURFEL_USE_OPTIMIZED="${SURFEL_USE_OPTIMIZED:-1}"
RUN_RENDER="${RUN_RENDER:-1}"
RUN_EVAL="${RUN_EVAL:-1}"
DRY_RUN="${DRY_RUN:-0}"
CONTINUE_ON_ERROR="${CONTINUE_ON_ERROR:-1}"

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

failed=()

fail_case() {
  local case_name="$1"
  local reason="$2"
  echo "failed: ${case_name}: ${reason}"
  failed+=("${case_name}:${reason}")
  [[ "$CONTINUE_ON_ERROR" == "1" ]]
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
  inference_dir="experiments/${case_name}/inference"
  prior_dir="${MATCHA_PRIOR_ROOT}_${MATCHA_PRIOR_TAG}/${case_name}"
  prior_manifest="${prior_dir}/mesh_manifest.json"
  trajectory_path="${inference_dir}/backward_${PHYSTWIN_TRAJECTORY_TAG}.pkl"
  binding_path="${inference_dir}/gtmesh_matcha_binding_${GT_MATCHA_TAG}.pkl"
  surfel_path="${inference_dir}/gtmesh_matcha_surfels_${GT_MATCHA_TAG}.pkl"
  optimized_surfel_path="${inference_dir}/gtmesh_matcha_surfels_${GT_MATCHA_TAG}_optimized.pkl"
  render_surfel_path="$surfel_path"
  out_prefix="gtmesh_matcha_${GT_MATCHA_TAG}"

  echo "==> $case_name frame_len=$frame_len train_start=$train_start tag=$GT_MATCHA_TAG"
  mkdir -p "$inference_dir"

  if [[ "$RUN_BUILD_PRIOR" == "1" ]]; then
    # shellcheck disable=SC2206
    prior_view_args=($MATCHA_PRIOR_VIEWS)
    prior_cmd=(
      "$PYTHON_BIN"
      build_dataset_mesh_matcha_prior.py
      --base_path "$BASE_PATH"
      --case_name "$case_name"
      --frame_idx "$train_start"
      --output_dir "$prior_dir"
      --views "${prior_view_args[@]}"
      --mask_dilate "$MATCHA_PRIOR_MASK_DILATE"
      --blend_original "$MATCHA_PRIOR_BLEND_ORIGINAL"
    )
    if [[ "$MATCHA_PRIOR_MODE" == "dense_fit" ]]; then
      prior_cmd=(
        "$PYTHON_BIN"
        build_dense_dataset_mesh_matcha_prior.py
        --base_path "$BASE_PATH"
        --case_name "$case_name"
        --frame_idx "$train_start"
        --output_dir "$prior_dir"
        --views "${prior_view_args[@]}"
        --mask_dilate "$MATCHA_PRIOR_MASK_DILATE"
        --blend_original "$MATCHA_PRIOR_BLEND_ORIGINAL"
        --face_multiplier "$MATCHA_DENSE_FACE_MULTIPLIER"
        --max_displacement "$MATCHA_DENSE_MAX_DISPLACEMENT"
        --fit_distance_threshold "$MATCHA_DENSE_FIT_DISTANCE_THRESHOLD"
        --fit_strength "$MATCHA_DENSE_FIT_STRENGTH"
        --smoothing_iterations "$MATCHA_DENSE_SMOOTHING_ITERATIONS"
        --smoothing_lambda "$MATCHA_DENSE_SMOOTHING_LAMBDA"
        --contact_z_quantile "$MATCHA_DENSE_CONTACT_Z_QUANTILE"
        --contact_weight "$MATCHA_DENSE_CONTACT_WEIGHT"
        --min_visible_views "$MATCHA_DENSE_MIN_VISIBLE_VIEWS"
      )
    elif [[ "$MATCHA_PRIOR_MODE" == "visible_points" ]]; then
      prior_cmd=(
        "$PYTHON_BIN"
        build_visible_point_mesh_matcha_prior.py
        --base_path "$BASE_PATH"
        --case_name "$case_name"
        --frame_idx "$train_start"
        --output_dir "$prior_dir"
        --views "${prior_view_args[@]}"
        --mask_dilate "$MATCHA_PRIOR_MASK_DILATE"
        --blend_original "$MATCHA_PRIOR_BLEND_ORIGINAL"
        --max_points "$MATCHA_VISIBLE_MAX_POINTS"
        --voxel_size "$MATCHA_VISIBLE_VOXEL_SIZE"
        --edge_multiplier "$MATCHA_VISIBLE_EDGE_MULTIPLIER"
        --max_edge_length "$MATCHA_VISIBLE_MAX_EDGE_LENGTH"
        --min_component_faces "$MATCHA_VISIBLE_MIN_COMPONENT_FACES"
        --plane_axis "$MATCHA_VISIBLE_PLANE_AXIS"
      )
    elif [[ "$MATCHA_PRIOR_MODE" != "dataset" ]]; then
      echo "unknown MATCHA_PRIOR_MODE=$MATCHA_PRIOR_MODE"
      fail_case "$case_name" "unknown prior mode" || exit 1
      continue
    fi
    if ! run_cmd "${prior_cmd[@]}"; then
      fail_case "$case_name" "GT mesh prior build failed" || exit 1
      continue
    fi
  fi
  if [[ "$DRY_RUN" != "1" && ! -f "$prior_manifest" ]]; then
    echo "missing GT mesh prior manifest: $prior_manifest"
    fail_case "$case_name" "prior" || exit 1
    continue
  fi
  if [[ "$DRY_RUN" != "1" ]]; then
    if ! "$PYTHON_BIN" - "$case_name" "$prior_manifest" <<'PY'
import json
import os
import sys

case_name, manifest_path = sys.argv[1], sys.argv[2]
with open(manifest_path, "r") as f:
    manifest = json.load(f)
manifest_case = manifest.get("case_name")
mesh_path = manifest.get("mesh_path")
source_mesh_path = manifest.get("source_mesh_path", "")
mesh_source = manifest.get("mesh_source", "")
if manifest_case != case_name:
    raise SystemExit(f"manifest case mismatch: expected {case_name}, got {manifest_case}")
if not mesh_path or not os.path.exists(mesh_path):
    raise SystemExit(f"manifest mesh missing: {mesh_path}")
source_norm = source_mesh_path.replace("\\", "/")
if source_mesh_path and mesh_source != "visible_points" and f"/{case_name}/" not in f"/{source_norm}":
    raise SystemExit(f"manifest source mesh is not under case {case_name}: {source_mesh_path}")
PY
    then
      fail_case "$case_name" "prior manifest validation failed" || exit 1
      continue
    fi
  fi

  needs_trajectory=0
  if [[ "$RUN_RENDER" == "1" || "$RUN_EVAL" == "1" ]]; then
    needs_trajectory=1
  fi
  if [[ "$DRY_RUN" != "1" && "$needs_trajectory" == "1" && ! -f "$trajectory_path" ]]; then
    echo "missing PhysTwin trajectory: $trajectory_path"
    fail_case "$case_name" "trajectory" || exit 1
    continue
  fi

  if [[ "$RUN_BIND" == "1" ]]; then
    if ! run_cmd "$PYTHON_BIN" bind_mesh_to_phystwin.py \
      --base_path "$BASE_PATH" \
      --case_name "$case_name" \
      --frame_idx "$train_start" \
      --mesh_source matcha \
      --matcha_manifest "$prior_manifest" \
      --knn_k "$MESH_KNN_K" \
      --max_faces 0 \
      --output_path "$binding_path"; then
      fail_case "$case_name" "mesh binding failed" || exit 1
      continue
    fi
  fi
  needs_binding=0
  if [[ "$RUN_BIND" == "1" || "$RUN_BUILD_SURFELS" == "1" || "$RUN_OPTIMIZE_SURFELS" == "1" || "$RUN_RENDER" == "1" ]]; then
    needs_binding=1
  fi
  if [[ "$DRY_RUN" != "1" && "$needs_binding" == "1" ]]; then
    if [[ ! -f "$binding_path" ]]; then
      echo "missing mesh binding: $binding_path"
      fail_case "$case_name" "binding" || exit 1
      continue
    fi
    if ! "$PYTHON_BIN" - "$case_name" "$binding_path" <<'PY'
import os
import pickle
import sys

case_name, binding_path = sys.argv[1], sys.argv[2]
with open(binding_path, "rb") as f:
    binding = pickle.load(f)
binding_case = binding.get("case_name")
mesh_path = binding.get("mesh_path", "")
if binding_case != case_name:
    raise SystemExit(f"binding case mismatch: expected {case_name}, got {binding_case}")
if mesh_path and f"/{case_name}/" not in f"/{mesh_path.replace(chr(92), '/')}":
    raise SystemExit(f"binding mesh is not under case {case_name}: {mesh_path}")
PY
    then
      fail_case "$case_name" "binding validation failed" || exit 1
      continue
    fi
  fi

  if [[ "$RUN_BUILD_SURFELS" == "1" ]]; then
    edge_args=()
    if [[ "$SURFEL_INCLUDE_EDGES" == "1" ]]; then
      edge_args+=(--include_edge_surfels)
    fi
    if ! run_cmd "$PYTHON_BIN" build_matcha_mesh_surfels.py \
      --binding_path "$binding_path" \
      --output_path "$surfel_path" \
      --barycentric_level "$SURFEL_BARY_LEVEL" \
      --normalized_scale "$SURFEL_NORMALIZED_SCALE" \
      --opacity "$SURFEL_OPACITY" \
      "${edge_args[@]}" \
      --edge_scale_multiplier "$SURFEL_EDGE_SCALE_MULTIPLIER" \
      --edge_samples "$SURFEL_EDGE_SAMPLES" \
      --edge_inset "$SURFEL_EDGE_INSET"; then
      fail_case "$case_name" "surfel build failed" || exit 1
      continue
    fi
  fi

  if [[ "$RUN_OPTIMIZE_SURFELS" == "1" ]]; then
    opt_extra_args=()
    if [[ "$SURFEL_OPT_OPACITY" == "1" ]]; then
      opt_extra_args+=(--optimize_opacity)
    fi
    if [[ "$SURFEL_OPT_SCALE" == "1" ]]; then
      opt_extra_args+=(--optimize_scale)
    fi
    if [[ "$SURFEL_SMOOTH_NORMALS" == "1" ]]; then
      opt_extra_args+=(--smooth_normals)
    fi
    # shellcheck disable=SC2206
    opt_view_args=($SURFEL_OPT_VIEWS)
    if ! run_cmd env \
      "CUDA_HOME=$MATCHA_CUDA_HOME" \
      "PATH=$MATCHA_CUDA_HOME/bin:$PATH" \
      "LD_LIBRARY_PATH=$MATCHA_CUDA_HOME/lib:$MATCHA_CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}" \
      conda run -n "$MATCHA_ENV" python optimize_matcha_mesh_surfels.py \
        --base_path "$BASE_PATH" \
        --case_name "$case_name" \
        --binding_path "$binding_path" \
        --surfel_path "$surfel_path" \
        --output_path "$optimized_surfel_path" \
        --frame_idx "$train_start" \
        --views "${opt_view_args[@]}" \
        --iterations "$SURFEL_OPT_ITERS" \
        --mask_dilate "$SURFEL_OPT_MASK_DILATE" \
        "${opt_extra_args[@]}"; then
      fail_case "$case_name" "surfel optimization failed" || exit 1
      continue
    fi
    render_surfel_path="$optimized_surfel_path"
  elif [[ "$SURFEL_USE_OPTIMIZED" == "1" && -f "$optimized_surfel_path" ]]; then
    render_surfel_path="$optimized_surfel_path"
  fi
  needs_surfel=0
  if [[ "$RUN_OPTIMIZE_SURFELS" == "1" || "$RUN_RENDER" == "1" ]]; then
    needs_surfel=1
  fi
  if [[ "$DRY_RUN" != "1" && "$needs_surfel" == "1" ]]; then
    if [[ ! -f "$render_surfel_path" ]]; then
      echo "missing surfel file: $render_surfel_path"
      fail_case "$case_name" "surfel" || exit 1
      continue
    fi
    if ! "$PYTHON_BIN" - "$case_name" "$render_surfel_path" <<'PY'
import pickle
import sys

case_name, surfel_path = sys.argv[1], sys.argv[2]
with open(surfel_path, "rb") as f:
    surfels = pickle.load(f)
surfel_case = surfels.get("case_name")
binding_path = surfels.get("binding_path", "")
if surfel_case != case_name:
    raise SystemExit(f"surfel case mismatch: expected {case_name}, got {surfel_case}")
if binding_path and f"/{case_name}/" not in f"/{binding_path.replace(chr(92), '/')}":
    raise SystemExit(f"surfel binding is not under case {case_name}: {binding_path}")
PY
    then
      fail_case "$case_name" "surfel validation failed" || exit 1
      continue
    fi
  fi

  if [[ "$RUN_RENDER" == "1" ]]; then
    render_extra_args=()
    if [[ "$SURFEL_HYBRID_BASE" == "1" ]]; then
      render_extra_args+=(--hybrid_mesh_base)
    fi
    if [[ "$SURFEL_CLIP_TO_MESH_MASK" == "1" ]]; then
      render_extra_args+=(--clip_to_mesh_mask)
    fi
    if [[ "$SURFEL_SMOOTH_NORMALS" == "1" ]]; then
      render_extra_args+=(--smooth_normals)
    fi
    if [[ -n "$SURFEL_RENDER_FPS" ]]; then
      render_extra_args+=(--fps "$SURFEL_RENDER_FPS")
    fi
    if ! run_cmd "$MATCHA_RENDER_PYTHON_BIN" render_matcha_mesh_surfels.py \
        --base_path "$BASE_PATH" \
        --case_name "$case_name" \
        --binding_path "$binding_path" \
        --surfel_path "$render_surfel_path" \
        --trajectory_path "$trajectory_path" \
        --start_frame "$train_start" \
        --end_frame 0 \
        --output_video "${inference_dir}/${out_prefix}.mp4" \
        --debug_video "${inference_dir}/${out_prefix}_debug.mp4" \
        --output_trajectory "${inference_dir}/${out_prefix}.pkl" \
        --mask_dir "${inference_dir}/${out_prefix}_masks" \
        --motion_mode "$SURFEL_MOTION_MODE" \
        --surfel_node_k "$SURFEL_NODE_K" \
        --node_rotation_k "$SURFEL_NODE_ROTATION_K" \
        --mesh_mask_backend "$SURFEL_MESH_MASK_BACKEND" \
        "${render_extra_args[@]}" \
        --hybrid_strength "$SURFEL_HYBRID_STRENGTH" \
        --hybrid_erode "$SURFEL_HYBRID_ERODE"; then
      fail_case "$case_name" "surfel render failed" || exit 1
      continue
    fi
  fi

  if [[ "$RUN_EVAL" == "1" ]]; then
    # shellcheck disable=SC2206
    eval_args=($BACKWARD_EVAL_FLAGS)
    if ! run_cmd "$PYTHON_BIN" evaluate_backward_render.py \
      --base_path "$BASE_PATH" \
      --case_name "$case_name" \
      --start_frame "$train_start" \
      --end_frame 0 \
      --video_name "${out_prefix}.mp4" \
      --trajectory_name "${out_prefix}.pkl" \
      --mask_dir_name "${out_prefix}_masks" \
      --output_name "metrics_${out_prefix}" \
      "${eval_args[@]}"; then
      fail_case "$case_name" "evaluation failed" || exit 1
      continue
    fi
  fi
done

if [[ "${#failed[@]}" -gt 0 ]]; then
  echo "GT mesh MAtCha training failed for: ${failed[*]}"
  exit 1
fi

echo "GT mesh MAtCha training complete."
