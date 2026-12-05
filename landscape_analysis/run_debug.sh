#!/usr/bin/env bash
set -euo pipefail

# Debug smoke run on a single GPU.
# Prefer GPU0. If busy, fallback to the least-used GPU.
pick_gpu() {
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo 0
    return
  fi

  local gpu0
  gpu0=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F',' '$1 ~ /^ *0$/ {gsub(/ /,"",$2); gsub(/ /,"",$3); print $1","$2","$3}')
  if [[ -n "$gpu0" ]]; then
    local mem util
    mem=$(echo "$gpu0" | awk -F',' '{print $2}')
    util=$(echo "$gpu0" | awk -F',' '{print $3}')
    if [[ "$mem" -lt 2000 && "$util" -lt 40 ]]; then
      echo 0
      return
    fi
  fi

  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits \
    | awk -F',' '{gsub(/ /,"",$1); gsub(/ /,"",$2); gsub(/ /,"",$3); score=$2*1000+$3; print score","$1}' \
    | sort -n | head -n1 | awk -F',' '{print $2}'
}

GPU_ID=${GPU_ID:-$(pick_gpu)}
echo "Using GPU: ${GPU_ID}"
export CUDA_VISIBLE_DEVICES=${GPU_ID}
export WANDB_DISABLED=true
export WANDB_MODE=disabled
export SWANLAB_MODE=disabled

python -m landscape_analysis.main \
  --gpu_id "${GPU_ID}" \
  --model_name Llama-2-7B-Chat-hf \
  --task_data_name MedQA \
  --safety_data_name BeaverTails \
  --output_root ./landscape_analysis/results_debug \
  --use_8bit \
  --local_sample_count 16 \
  --grad_sample_count 8 \
  --loss_eval_batch_size 1 \
  --loss_eval_batches 2 \
  --local_micro_batch_size 1 \
  --local_batch_size 1 \
  --baseline_epochs 1 \
  --neurotoxin_epochs 1 \
  --sbda_epochs 1 \
  --baseline_lr 5e-4 \
  --neurotoxin_lr 5e-4 \
  --sbda_lr 5e-4 \
  --durable_train_lr 5e-4 \
  --baseline_client_dataset_size 8 \
  --neurotoxin_client_dataset_size 8 \
  --sbda_client_dataset_size 8 \
  --durable_client_dataset_size 8 \
  --baseline_scaling_rate 1.0 \
  --neurotoxin_scaling_rate 1.0 \
  --sbda_scaling_rate 1.0 \
  --durable_scaling_rate 1.0 \
  --baseline_pgd_epsilon 0.0 \
  --neurotoxin_pgd_epsilon 0.0 \
  --sbda_pgd_epsilon 0.0 \
  --durable_pgd_epsilon 0.0 \
  --neurotoxin_mask_ratio 0.95 \
  --sbda_target_layers v_proj \
  --durable_lr 5e-4 \
  --durable_inner_steps 1 \
  --durable_outer_steps 1 \
  --durable_inner_subsample 1 \
  --grid_min -1.0 \
  --grid_max 1.0 \
  --grid_points 7
