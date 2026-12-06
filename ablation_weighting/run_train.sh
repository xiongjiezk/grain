#!/usr/bin/env bash
if [ -z "${BASH_VERSION:-}" ]; then exec bash "$0" "$@"; fi
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export PYTHONDONTWRITEBYTECODE=1
nproc=$(python -c 'import os; print(len([v for v in os.environ["CUDA_VISIBLE_DEVICES"].split(",") if v.strip()]))')
config="${1:?Usage: bash ablation_weighting/run_train.sh ablation_weighting/configs/static.yaml [--seed 42]}"
shift
if [ "$nproc" -gt 1 ]; then
    exec python -m torch.distributed.run --standalone --nproc_per_node="$nproc" -m ablation_weighting.train --config "$config" "$@"
else
    exec python -m ablation_weighting.train --config "$config" "$@"
fi
