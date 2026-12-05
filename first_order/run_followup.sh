#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1
PYTHON=/data/sty/.conda/envs/py310/bin/python
run_root=${1:-first_order/followup_runs}
result_root=${2:-first_order/followup_results}
mkdir -p "$run_root"
for seed in 42 123 3407; do
  output="$run_root/seed_$seed"
  if [[ -e "$output/config.json" ]]; then
    "$PYTHON" -c 'import json,sys; assert json.load(open(sys.argv[1]))["status"]=="complete"' "$output/status.json"
    continue
  fi
  diagnostic_args=()
  if [[ "$seed" == 42 ]]; then diagnostic_args=(--diagnostics); fi
  "$PYTHON" first_order/followup.py --output "$output" --seed "$seed" "${diagnostic_args[@]}" > "$run_root/seed_${seed}.log" 2>&1
done
"$PYTHON" first_order/summarize_followup.py --root "$run_root" --output "$result_root"
