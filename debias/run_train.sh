#!/usr/bin/env bash
if [ -z "${BASH_VERSION:-}" ]; then exec bash "$0" "$@"; fi
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export PYTHONDONTWRITEBYTECODE=1
nproc=$(python -c 'import os; print(len([v for v in os.environ["CUDA_VISIBLE_DEVICES"].split(",") if v.strip()]))')
if [ "$nproc" -gt 1 ]; then
    exec python -m torch.distributed.run --standalone --nproc_per_node="$nproc" -m debias.train --config "${1:-debias/config.yaml}" "${@:2}"
else
    exec python -m debias.train --config "${1:-debias/config.yaml}" "${@:2}"
fi
