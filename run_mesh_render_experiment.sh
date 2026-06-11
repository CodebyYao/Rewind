#!/usr/bin/env bash
set -uo pipefail

BASE_PATH="${BASE_PATH:-./data/different_types}"
PYTHON_BIN="${PYTHON_BIN:-python}"
EXP_TAG="${EXP_TAG:-split50_50}"
SPLIT_RATIO="${SPLIT_RATIO:-0.5}"
MESH_TAG="${MESH_TAG:-${EXP_TAG}}"
MESH_SOURCES="${MESH_SOURCES:-dataset_prior matcha}"
MATCHA_OUTPUT_ROOT="${MATCHA_OUTPUT_ROOT:-./matcha_output}"
MATCHA_TAG="${MATCHA_TAG:-${EXP_TAG}}"
MESH_KNN_K="${MESH_KNN_K:-8}"
MESH_MAX_FACES="${MESH_MAX_FACES:-50000}"
PHYSTWIN_TRAJECTORY_TAG="${PHYSTWIN_TRAJECTORY_TAG:-${EXP_TAG}}"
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
  phystwin_traj="${inference_dir}/backward_${PHYSTWIN_TRAJECTORY_TAG}.pkl"
  echo "==> $case_name frame_len=$frame_len train_start=$train_start trajectory=$phystwin_traj"
  if [[ "$DRY_RUN" != "1" && ! -f "$phystwin_traj" ]]; then
    echo "missing PhysTwin trajectory: $phystwin_traj"
    failed+=("${case_name}:trajectory")
    [[ "$CONTINUE_ON_ERROR" == "1" ]] || exit 1
    continue
  fi
  mkdir -p "$inference_dir"

  for mesh_source in $MESH_SOURCES; do
    case "$mesh_source" in
      dataset_prior)
        out_prefix="mesh_dataset_${MESH_TAG}"
        binding_path="${inference_dir}/dataset_mesh_binding_${MESH_TAG}.pkl"
        bind_args=(--mesh_source dataset_prior)
        max_faces=0
        ;;
      matcha)
        out_prefix="mesh_matcha_${MESH_TAG}"
        binding_path="${inference_dir}/matcha_mesh_binding_${MESH_TAG}.pkl"
        manifest_path="${MATCHA_OUTPUT_ROOT}_${MATCHA_TAG}/${case_name}/mesh_manifest.json"
        bind_args=(--mesh_source matcha --matcha_manifest "$manifest_path")
        max_faces="$MESH_MAX_FACES"
        if [[ "$DRY_RUN" != "1" && ! -f "$manifest_path" ]]; then
          echo "missing MAtCha manifest: $manifest_path"
          failed+=("${case_name}:matcha_manifest")
          [[ "$CONTINUE_ON_ERROR" == "1" ]] || exit 1
          continue
        fi
        ;;
      *)
        echo "unknown mesh source: $mesh_source"
        failed+=("${case_name}:${mesh_source}")
        [[ "$CONTINUE_ON_ERROR" == "1" ]] || exit 1
        continue
        ;;
    esac

    run_cmd "$PYTHON_BIN" bind_mesh_to_phystwin.py \
      --base_path "$BASE_PATH" \
      --case_name "$case_name" \
      --frame_idx "$train_start" \
      "${bind_args[@]}" \
      --knn_k "$MESH_KNN_K" \
      --max_faces "$max_faces" \
      --output_path "$binding_path"

    run_cmd "$PYTHON_BIN" render_bound_mesh.py \
      --base_path "$BASE_PATH" \
      --case_name "$case_name" \
      --binding_path "$binding_path" \
      --trajectory_path "$phystwin_traj" \
      --start_frame "$train_start" \
      --end_frame 0 \
      --output_video "${inference_dir}/${out_prefix}.mp4" \
      --debug_video "${inference_dir}/${out_prefix}_debug.mp4" \
      --output_trajectory "${inference_dir}/${out_prefix}.pkl" \
      --mask_dir "${inference_dir}/${out_prefix}_masks"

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
      --output_name "mesh_metrics_${out_prefix#mesh_}" \
      "${eval_args[@]}"
  done
done

if [[ "${#failed[@]}" -gt 0 ]]; then
  echo "Mesh render experiment failed for: ${failed[*]}"
  exit 1
fi

echo "Mesh render experiment complete."
