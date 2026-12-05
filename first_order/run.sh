#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1
PYTHON=/data/sty/.conda/envs/py310/bin/python
run_root=${1:-first_order/runs}
result_root=${2:-first_order/results}
mkdir -p "$run_root"
for seed in 42 123 3407; do
  for k in 2 4 8; do
    output="$run_root/seed_${seed}_k_${k}_measured"
    if [[ -e "$output/config.json" ]]; then
      echo "Run already exists: $output; supply a fresh run root as argument 1." >&2
      exit 1
    fi
    "$PYTHON" first_order/experiment.py --output "$output" --seed "$seed" --k "$k" --checkpoint > "$run_root/seed_${seed}_k_${k}_measured.log" 2>&1
  done
done
"$PYTHON" first_order/summarize.py "$run_root"/seed_*_measured --output "$result_root"
"$PYTHON" first_order/audit_results.py --root "$run_root" > "$result_root/audit.json"
