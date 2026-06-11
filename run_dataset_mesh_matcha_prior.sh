#!/usr/bin/env bash
set -uo pipefail

BASE_PATH="${BASE_PATH:-./data/different_types}"
PYTHON_BIN="${PYTHON_BIN:-python}"
SPLIT_RATIO="${SPLIT_RATIO:-0.5}"
EXP_TAG="${EXP_TAG:-split50_50}"
MATCHA_PRIOR_TAG="${MATCHA_PRIOR_TAG:-${EXP_TAG}_datasetmesh_prior}"
MATCHA_PRIOR_ROOT="${MATCHA_PRIOR_ROOT:-./matcha_mesh_prior}"
MATCHA_PRIOR_VIEWS="${MATCHA_PRIOR_VIEWS:-0 1 2}"
MATCHA_PRIOR_MASK_DILATE="${MATCHA_PRIOR_MASK_DILATE:-3}"
MATCHA_PRIOR_BLEND_ORIGINAL="${MATCHA_PRIOR_BLEND_ORIGINAL:-0.25}"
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
  output_dir="${MATCHA_PRIOR_ROOT}_${MATCHA_PRIOR_TAG}/${case_name}"
  echo "==> $case_name frame_len=$frame_len train_start=$train_start output=$output_dir"

  # shellcheck disable=SC2206
  view_args=($MATCHA_PRIOR_VIEWS)
  run_cmd "$PYTHON_BIN" build_dataset_mesh_matcha_prior.py \
    --base_path "$BASE_PATH" \
    --case_name "$case_name" \
    --frame_idx "$train_start" \
    --output_dir "$output_dir" \
    --views "${view_args[@]}" \
    --mask_dilate "$MATCHA_PRIOR_MASK_DILATE" \
    --blend_original "$MATCHA_PRIOR_BLEND_ORIGINAL"

  if [[ "$DRY_RUN" != "1" && ! -f "${output_dir}/mesh_manifest.json" ]]; then
    echo "missing generated manifest: ${output_dir}/mesh_manifest.json"
    failed+=("$case_name")
    [[ "$CONTINUE_ON_ERROR" == "1" ]] || exit 1
  fi
done

if [[ "${#failed[@]}" -gt 0 ]]; then
  echo "Dataset mesh MAtCha prior failed for: ${failed[*]}"
  exit 1
fi

echo "Dataset mesh MAtCha prior complete."
