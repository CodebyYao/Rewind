#!/usr/bin/env bash
set -uo pipefail

BASE_PATH="${BASE_PATH:-./data/different_types}"
PYTHON_BIN="${PYTHON_BIN:-python}"
MATCHA_ENV="${MATCHA_ENV:-matcha}"
MATCHA_CUDA_HOME="${MATCHA_CUDA_HOME:-/root/miniconda3/envs/${MATCHA_ENV}}"
SPLIT_RATIO="${SPLIT_RATIO:-0.5}"
EXP_TAG="${EXP_TAG:-split50_50}"
SURFEL_TAG="${SURFEL_TAG:-${EXP_TAG}_matcha_surfels}"
MATCHA_PRIOR_ROOT="${MATCHA_PRIOR_ROOT:-./matcha_mesh_prior}"
MATCHA_PRIOR_TAG="${MATCHA_PRIOR_TAG:-${EXP_TAG}_datasetmesh_prior}"
PHYSTWIN_TRAJECTORY_TAG="${PHYSTWIN_TRAJECTORY_TAG:-${EXP_TAG}}"
MESH_KNN_K="${MESH_KNN_K:-8}"
SURFEL_BARY_LEVEL="${SURFEL_BARY_LEVEL:-2}"
SURFEL_NORMALIZED_SCALE="${SURFEL_NORMALIZED_SCALE:-0.5}"
SURFEL_OPACITY="${SURFEL_OPACITY:-0.95}"
SURFEL_INCLUDE_EDGES="${SURFEL_INCLUDE_EDGES:-0}"
SURFEL_EDGE_SCALE_MULTIPLIER="${SURFEL_EDGE_SCALE_MULTIPLIER:-0.8}"
SURFEL_HYBRID_BASE="${SURFEL_HYBRID_BASE:-0}"
SURFEL_HYBRID_STRENGTH="${SURFEL_HYBRID_STRENGTH:-0.65}"
SURFEL_HYBRID_ERODE="${SURFEL_HYBRID_ERODE:-1}"
OPTIMIZE_SURFELS="${OPTIMIZE_SURFELS:-0}"
SURFEL_OPT_ITERS="${SURFEL_OPT_ITERS:-500}"
SURFEL_OPT_VIEWS="${SURFEL_OPT_VIEWS:-0 1 2}"
SURFEL_OPT_MASK_DILATE="${SURFEL_OPT_MASK_DILATE:-3}"
SURFEL_OPT_OPACITY="${SURFEL_OPT_OPACITY:-0}"
SURFEL_OPT_SCALE="${SURFEL_OPT_SCALE:-0}"
BACKWARD_EVAL_FLAGS="${BACKWARD_EVAL_FLAGS:-}"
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
  binding_path="${inference_dir}/matcha_surfels_mesh_binding_${SURFEL_TAG}.pkl"
  surfel_path="${inference_dir}/matcha_surfels_params_${SURFEL_TAG}.pkl"
  render_surfel_path="$surfel_path"
  out_prefix="matcha_surfels_${SURFEL_TAG}"

  echo "==> $case_name frame_len=$frame_len train_start=$train_start"
  mkdir -p "$inference_dir"
  if [[ "$DRY_RUN" != "1" && ! -f "$prior_manifest" ]]; then
    echo "missing prior manifest: $prior_manifest"
    echo "run run_dataset_mesh_matcha_prior.sh first, or set MATCHA_PRIOR_TAG."
    failed+=("${case_name}:prior")
    [[ "$CONTINUE_ON_ERROR" == "1" ]] || exit 1
    continue
  fi
  if [[ "$DRY_RUN" != "1" && ! -f "$trajectory_path" ]]; then
    echo "missing PhysTwin trajectory: $trajectory_path"
    failed+=("${case_name}:trajectory")
    [[ "$CONTINUE_ON_ERROR" == "1" ]] || exit 1
    continue
  fi

  run_cmd "$PYTHON_BIN" bind_mesh_to_phystwin.py \
    --base_path "$BASE_PATH" \
    --case_name "$case_name" \
    --frame_idx "$train_start" \
    --mesh_source matcha \
    --matcha_manifest "$prior_manifest" \
    --knn_k "$MESH_KNN_K" \
    --max_faces 0 \
    --output_path "$binding_path"

  run_cmd "$PYTHON_BIN" build_matcha_mesh_surfels.py \
    --binding_path "$binding_path" \
    --output_path "$surfel_path" \
    --barycentric_level "$SURFEL_BARY_LEVEL" \
    --normalized_scale "$SURFEL_NORMALIZED_SCALE" \
    --opacity "$SURFEL_OPACITY" \
    $([[ "$SURFEL_INCLUDE_EDGES" == "1" ]] && printf '%s' "--include_edge_surfels") \
    --edge_scale_multiplier "$SURFEL_EDGE_SCALE_MULTIPLIER"

  if [[ "$OPTIMIZE_SURFELS" == "1" ]]; then
    optimized_surfel_path="${inference_dir}/matcha_surfels_params_${SURFEL_TAG}_optimized.pkl"
    # shellcheck disable=SC2206
    opt_view_args=($SURFEL_OPT_VIEWS)
    opt_extra_args=()
    if [[ "$SURFEL_OPT_OPACITY" == "1" ]]; then
      opt_extra_args+=(--optimize_opacity)
    fi
    if [[ "$SURFEL_OPT_SCALE" == "1" ]]; then
      opt_extra_args+=(--optimize_scale)
    fi
    run_cmd env \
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
        "${opt_extra_args[@]}"
    render_surfel_path="$optimized_surfel_path"
  fi

  run_cmd env \
    "CUDA_HOME=$MATCHA_CUDA_HOME" \
    "PATH=$MATCHA_CUDA_HOME/bin:$PATH" \
    "LD_LIBRARY_PATH=$MATCHA_CUDA_HOME/lib:$MATCHA_CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}" \
    conda run -n "$MATCHA_ENV" python render_matcha_mesh_surfels.py \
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
      $([[ "$SURFEL_HYBRID_BASE" == "1" ]] && printf '%s' "--hybrid_mesh_base") \
      --hybrid_strength "$SURFEL_HYBRID_STRENGTH" \
      --hybrid_erode "$SURFEL_HYBRID_ERODE"

  # shellcheck disable=SC2206
  eval_args=($BACKWARD_EVAL_FLAGS)
  run_cmd "$PYTHON_BIN" evaluate_backward_render.py \
    --base_path "$BASE_PATH" \
    --case_name "$case_name" \
    --start_frame "$train_start" \
    --end_frame 0 \
    --video_name "${out_prefix}.mp4" \
    --trajectory_name "${out_prefix}.pkl" \
    --mask_dir_name "${out_prefix}_masks" \
    --output_name "metrics_${out_prefix}" \
    "${eval_args[@]}"
done

if [[ "${#failed[@]}" -gt 0 ]]; then
  echo "MAtCha surfels experiment failed for: ${failed[*]}"
  exit 1
fi

echo "MAtCha surfels experiment complete."
