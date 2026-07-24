#!/usr/bin/env bash
set -euo pipefail

SYSTEM="${1:-20pool}"
TOTAL_ITER="${TOTAL_ITER:-16}"
RUN_TAG="${RUN_TAG:-segmented_${SYSTEM}}"
DRY_RUN="${DRY_RUN:-0}"

case "$SYSTEM" in
  5pool)
    POOL_CONFIG="5"
    TOTAL_DAYS="${TOTAL_DAYS:-20000}"
    WORKERS="${WORKERS:-1}"
    DEFAULT_VD_WORKERS="5"
    MAX_EPOCH_NN="30"
    CLIP="0.3"
    ROUTING="two_tier"
    SIMPLIFIED_FLAG="--no-simplified"
    EXTRA_ENV=("PARAM_5POOL_SCENARIO=table3_unbalanced" "PARAM_5POOL_PHI=30,35")
    ;;
  10pool)
    POOL_CONFIG="10"
    TOTAL_DAYS="${TOTAL_DAYS:-100000}"
    WORKERS="${WORKERS:-4}"
    DEFAULT_VD_WORKERS="5"
    MAX_EPOCH_NN="15"
    CLIP="0.5"
    ROUTING="two_tier"
    SIMPLIFIED_FLAG="--simplified"
    EXTRA_ENV=()
    ;;
  20pool)
    POOL_CONFIG="20"
    TOTAL_DAYS="${TOTAL_DAYS:-100000}"
    WORKERS="${WORKERS:-4}"
    DEFAULT_VD_WORKERS="2"
    MAX_EPOCH_NN="15"
    CLIP="0.5"
    ROUTING="random"
    SIMPLIFIED_FLAG="--simplified"
    EXTRA_ENV=()
    ;;
  *)
    echo "Usage: $0 [5pool|10pool|20pool]" >&2
    exit 2
    ;;
esac

if (( TOTAL_ITER < 1 )); then
  echo "TOTAL_ITER must be at least 1." >&2
  exit 2
fi

if (( WORKERS < 1 )); then
  echo "WORKERS must be at least 1." >&2
  exit 2
fi

if (( TOTAL_DAYS % WORKERS != 0 )); then
  echo "TOTAL_DAYS must divide evenly by WORKERS." >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
DAYS_PER_ACTOR=$(( TOTAL_DAYS / WORKERS ))
VD_WORKERS="${VD_WORKERS:-$DEFAULT_VD_WORKERS}"

cd "$REPO_DIR"

BASE_COMMAND=(
  python run_pipeline.py
  --pool_config "$POOL_CONFIG"
  --max_epoch "$DAYS_PER_ACTOR"
  --num_cpu "$WORKERS"
  --NN_choice 2
  --max_epoch_NN "$MAX_EPOCH_NN"
  --num_hidden 1
  --lr 0.0001
  --clip "$CLIP"
  --wider 2
  --basis_function Vd
  --memory_window 1
  --initial_policy empirical
  --simulation_qmax 50
  --decomp_qmax 15
  --vd_workers "$VD_WORKERS"
  --full_share_routing "$ROUTING"
  --sparse_decomp
  --run_tag "$RUN_TAG"
  "$SIMPLIFIED_FLAG"
)

echo "Segmented replication run"
echo "  system: ${SYSTEM}"
echo "  total iterations: ${TOTAL_ITER}"
echo "  total simulation days per iteration: ${TOTAL_DAYS}"
echo "  workers: ${WORKERS}"
echo "  simulation days per actor: ${DAYS_PER_ACTOR}"
echo "  Vd precomputation workers: ${VD_WORKERS}"
echo "  run tag: ${RUN_TAG}"
echo

for target_iter in $(seq 1 "$TOTAL_ITER"); do
  COMMAND=("${BASE_COMMAND[@]}" --max_iter "$target_iter")
  if (( target_iter > 1 )); then
    COMMAND+=(--resume)
  fi
  ENV_COMMAND=(env)
  if (( ${#EXTRA_ENV[@]} > 0 )); then
    ENV_COMMAND+=("${EXTRA_ENV[@]}")
  fi
  ENV_COMMAND+=("${COMMAND[@]}")

  echo "Starting segmented target ${target_iter}/${TOTAL_ITER}"
  if [[ "$DRY_RUN" == "1" ]]; then
    printf '  '
    printf '%q ' "${ENV_COMMAND[@]}"
    printf '\n'
  else
    "${ENV_COMMAND[@]}"
  fi
  echo "Completed segmented target ${target_iter}/${TOTAL_ITER}"
  echo
done
