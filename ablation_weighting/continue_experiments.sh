#!/usr/bin/env bash
# Evaluate the existing uniform model, then train the remaining three variants.
if [ -z "${BASH_VERSION:-}" ]; then exec bash "$0" "$@"; fi
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
SEED=42
GPUS="${CUDA_VISIBLE_DEVICES:-2}"
BACKGROUND=0
LOG_DIR=""
usage() {
  cat <<'EOF'
Usage: bash ablation_weighting/continue_experiments.sh [options]
  --seed N         Existing uniform seed and seed for all remaining runs (default: 42)
  --gpus IDS       Visible physical GPUs, e.g. 2 or 0,1,2 (default: environment or 2)
  --background     Start with nohup and return immediately
  --foreground     Run in the current terminal (default)
  --help           Show this help
Activate the training Python environment before launching this script.
EOF
}
while [[ $# -gt 0 ]]; do
  case "$1" in
    --seed|--gpus|--log-dir)
      [[ $# -ge 2 ]] || { echo "Missing value for $1" >&2; exit 2; }
      case "$1" in --seed) SEED="$2";; --gpus) GPUS="$2";; --log-dir) LOG_DIR="$2";; esac
      shift 2;;
    --background) BACKGROUND=1; shift;;
    --foreground) BACKGROUND=0; shift;;
    --help|-h) usage; exit 0;;
    *) echo "Unknown argument: $1" >&2; usage; exit 2;;
  esac
done
[[ "$SEED" =~ ^[0-9]+$ ]] || { echo 'Seed must be a nonnegative integer' >&2; exit 2; }
[[ "$GPUS" =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo 'GPUs must be comma-separated numeric IDs' >&2; exit 2; }
export CUDA_VISIBLE_DEVICES="$GPUS"
export PYTHONDONTWRITEBYTECODE=1
UNIFORM_DIR="$ROOT/ablation_weighting/runs/uniform_seed${SEED}"
[[ -f "$UNIFORM_DIR/best_model/pytorch_model.bin" || -f "$UNIFORM_DIR/best_model/model.safetensors" ]] || {
  echo "Missing uniform best-model weights: $UNIFORM_DIR/best_model" >&2; exit 1;
}
[[ -f "$UNIFORM_DIR/resolved_config.json" ]] || {
  echo "Missing original uniform run configuration: $UNIFORM_DIR/resolved_config.json" >&2; exit 1;
}
for mode in static dynamic gumbel; do
  if [[ -f "ablation_weighting/runs/${mode}_seed${SEED}/resolved_config.json" ]]; then
    echo "Existing run: ${mode}_seed${SEED}. Archive it before starting; it will not be overwritten." >&2
    exit 1
  fi
done
mkdir -p "$ROOT/ablation_weighting/logs"
if [[ -z "$LOG_DIR" ]]; then
  LOG_DIR="$(mktemp -d "$ROOT/ablation_weighting/logs/continue_seed${SEED}_$(date +%Y%m%d_%H%M%S)_XXXXXX")"
fi
mkdir -p "$LOG_DIR"
if [[ "$BACKGROUND" == 1 ]]; then
  nohup bash "$ROOT/ablation_weighting/continue_experiments.sh" \
    --seed "$SEED" --gpus "$GPUS" --foreground --log-dir "$LOG_DIR" \
    > "$LOG_DIR/launcher.log" 2>&1 < /dev/null &
  pid=$!
  echo "$pid" > "$LOG_DIR/pipeline.pid"
  echo "Started pipeline PID: $pid"
  echo "Logs: $LOG_DIR"
  echo "Follow: tail -f '$LOG_DIR/launcher.log'"
  echo "Status: cat '$LOG_DIR/status.txt'"
  exit 0
fi
# Atomic lock prevents two pipelines targeting the same output directories.
LOCK="$ROOT/ablation_weighting/logs/.continue_seed${SEED}.lock"
if ! mkdir "$LOCK" 2>/dev/null; then
  echo "Pipeline lock exists: $LOCK. Check its PID before removing a stale lock." >&2
  exit 1
fi
echo "$$" > "$LOCK/pid"
echo "$$" > "$LOG_DIR/pipeline.pid"
exec > >(tee -a "$LOG_DIR/pipeline.log") 2>&1
STAGE=initialization
finish() {
  code=$?
  trap - EXIT
  if [[ "$code" -eq 0 ]]; then
    echo "SUCCESS $(date '+%Y-%m-%d %H:%M:%S')" > "$LOG_DIR/status.txt"
  else
    echo "FAILED stage=$STAGE exit=$code $(date '+%Y-%m-%d %H:%M:%S')" > "$LOG_DIR/status.txt"
  fi
  cat "$LOG_DIR/status.txt"
  rm -f "$LOCK/pid"
  rmdir "$LOCK"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
echo "RUNNING pid=$$" > "$LOG_DIR/status.txt"
echo "Seed=$SEED GPUs=$GPUS Python=$(command -v python)"
echo "Only evaluating uniform; it will NOT be trained."
STAGE=uniform_evaluation
bash ablation_weighting/run_train.sh ablation_weighting/configs/uniform.yaml \
  --seed "$SEED" --eval-checkpoint "$UNIFORM_DIR/best_model" \
  2>&1 | tee "$LOG_DIR/uniform_evaluation.log"
# The checkpoint explicitly used above is the validation-selected best_model.
# Keep a backup if a previous final metric file exists.
if [[ -f "$UNIFORM_DIR/best_valid_metrics.json" ]]; then
  cp "$UNIFORM_DIR/best_valid_metrics.json" "$LOG_DIR/uniform_previous_best_valid_metrics.json"
fi
cp "$UNIFORM_DIR/checkpoint_metrics.json" "$UNIFORM_DIR/best_valid_metrics.json"
for mode in static dynamic gumbel; do
  STAGE="${mode}_training"
  echo "Starting $STAGE"
  echo "RUNNING stage=$STAGE pid=$$" > "$LOG_DIR/status.txt"
  bash ablation_weighting/run_train.sh "ablation_weighting/configs/${mode}.yaml" \
    --seed "$SEED" 2>&1 | tee "$LOG_DIR/${mode}_training.log"
done
STAGE=summary
# Snapshot only this pipeline's seed; do not mix in unrelated runs.
for mode in uniform static dynamic gumbel; do
  source_dir="$ROOT/ablation_weighting/runs/${mode}_seed${SEED}"
  target_dir="$LOG_DIR/summary_inputs/${mode}_seed${SEED}"
  mkdir -p "$target_dir"
  cp "$source_dir/resolved_config.json" "$source_dir/best_valid_metrics.json" "$target_dir/"
done
python -m ablation_weighting.summarize --runs "$LOG_DIR/summary_inputs" | tee "$LOG_DIR/summary.json"
echo "Finished. Summary: $LOG_DIR/summary.json"
