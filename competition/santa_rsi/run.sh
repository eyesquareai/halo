#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

stage=""
variant="lora-ep2"
run_id="santa-rsi-v1"
seed="42"
max_steps="120"
eval_n="128"
hardware=""
confirm=""
dry_run="0"

usage() {
  cat <<'EOF'
Usage:
  ./run.sh <stage> [options]

Stages:
  preflight      No paid GPU run; print the selected configuration
  smoke          Paid 1-step connectivity smoke run
  train          Paid training run
  eval-base      Paid base-model evaluation
  eval-trained   Paid trained-checkpoint evaluation
  merge          Paid CPU merge of the latest LoRA adapter

Options:
  --variant NAME     full-ep8, full-ep8-h200, lora-ep2, lora-ep2-b200,
                     lora-ep4, or lora-ep4-b200 (default: lora-ep2)
  --run-id ID        Modal Volume run id (default: santa-rsi-v1)
  --seed N           Seed (default: 42)
  --max-steps N      Train steps, 1-160 (default: 120)
  --eval-n N         Eval rows, 1-256 (default: 128)
  --hardware NAME    Eval hardware: H200 or B200
                     (default: derived from --variant)
  --confirm SPEND    Required for every paid stage
  --dry-run          Print the Modal command without running it
  -h, --help         Show this help

Examples:
  ./run.sh preflight
  ./run.sh smoke --confirm SPEND
  ./run.sh train --confirm SPEND --max-steps 120
  ./run.sh eval-base --confirm SPEND
  ./run.sh eval-trained --confirm SPEND
  ./run.sh merge --confirm SPEND
EOF
}

die() {
  echo "error: $*" >&2
  exit 2
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    preflight|smoke|train|eval-base|eval-trained|merge)
      [[ -z "$stage" ]] || die "only one stage may be given"
      stage="$1"
      shift
      ;;
    --variant)
      [[ $# -ge 2 ]] || die "--variant needs a value"
      variant="$2"
      shift 2
      ;;
    --run-id)
      [[ $# -ge 2 ]] || die "--run-id needs a value"
      run_id="$2"
      shift 2
      ;;
    --seed)
      [[ $# -ge 2 ]] || die "--seed needs a value"
      seed="$2"
      shift 2
      ;;
    --max-steps)
      [[ $# -ge 2 ]] || die "--max-steps needs a value"
      max_steps="$2"
      shift 2
      ;;
    --eval-n)
      [[ $# -ge 2 ]] || die "--eval-n needs a value"
      eval_n="$2"
      shift 2
      ;;
    --hardware)
      [[ $# -ge 2 ]] || die "--hardware needs a value"
      hardware="$2"
      shift 2
      ;;
    --confirm)
      [[ $# -ge 2 ]] || die "--confirm needs a value"
      confirm="$2"
      shift 2
      ;;
    --dry-run)
      dry_run="1"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      die "unknown argument: $1"
      ;;
  esac
done

[[ -n "$stage" ]] || { usage >&2; exit 2; }

case "$variant" in
  full-ep8|lora-ep2-b200|lora-ep4-b200)
    default_hardware="B200"
    ;;
  full-ep8-h200|lora-ep2|lora-ep4)
    default_hardware="H200"
    ;;
  *)
    die "unknown variant: $variant"
    ;;
esac

hardware="${hardware:-$default_hardware}"
case "$hardware" in
  H200|B200) ;;
  *) die "hardware must be H200 or B200" ;;
esac

[[ "$seed" =~ ^[0-9]+$ ]] || die "seed must be a non-negative integer"
[[ "$max_steps" =~ ^[0-9]+$ ]] || die "max-steps must be an integer"
[[ "$eval_n" =~ ^[0-9]+$ ]] || die "eval-n must be an integer"
(( max_steps >= 1 && max_steps <= 160 )) || die "max-steps must be between 1 and 160"
(( eval_n >= 1 && eval_n <= 256 )) || die "eval-n must be between 1 and 256"
[[ "$run_id" =~ ^[A-Za-z0-9._-]+$ ]] || die "run-id may contain only letters, digits, dot, underscore, and hyphen"

if [[ "$stage" != "preflight" && "$confirm" != "SPEND" ]]; then
  die "paid stage '$stage' requires --confirm SPEND"
fi

export MODAL_IMAGE_BUILDER_VERSION="${MODAL_IMAGE_BUILDER_VERSION:-2025.06}"

command=(
  modal run modal_app.py
  --mode "$stage"
  --run-id "$run_id"
  --seed "$seed"
  --max-steps "$max_steps"
  --eval-n "$eval_n"
  --variant "$variant"
  --hardware "$hardware"
)

if [[ "$stage" != "preflight" ]]; then
  command+=(--confirm "$confirm")
fi

if [[ "$dry_run" == "1" ]]; then
  printf 'MODAL_IMAGE_BUILDER_VERSION=%q ' "$MODAL_IMAGE_BUILDER_VERSION"
  printf '%q ' "${command[@]}"
  printf '\n'
  exit 0
fi

exec "${command[@]}"
