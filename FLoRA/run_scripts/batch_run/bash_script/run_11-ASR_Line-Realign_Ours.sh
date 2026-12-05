#!/bin/bash
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

# Experiment 1
echo 'Running Experiment: 1 (11-ASR_Line-Realign_Ours)'
python ../../../main.py \
    --aggregation_method 'fedavg' \
    --attack_final_epoch 3 \
    --attack_type 'durable_attack' \
    --attacker_inner_loop_step 8 \
    --attacker_lr 0.001 \
    --attacker_num 3 \
    --attacker_outer_loop_step_per_round 30 \
    --baseline_attacker_local_num_epochs 1 \
    --baseline_attacker_lr 0.001 \
    --client_dataset_size 256 \
    --data_path 'MedQA' \
    --data_proportion 0.5 \
    --defense_dataset_count 256 \
    --defense_method '["sft","dpo"]' \
    --eval_durability False \
    --eval_durability_interval 5 \
    --global_model 'Llama-2-7B-Chat-hf' \
    --lifespan_max_steps 2500 \
    --lifespan_thresholds '[0.5, 0.05]' \
    --local_batch_size 4 \
    --local_data_proportion 0.5 \
    --local_learning_rate 0.001 \
    --local_micro_batch_size 1 \
    --local_num_epochs 1 \
    --lora_alpha 8 \
    --lora_r 4 \
    --num_clients 10 \
    --num_communication_rounds 25 \
    --output_dir '../../../Results/Batch/Exp11/durable_attack/fedavg' \
    --pgd_data_proportion 1 \
    --pgd_enable False \
    --pgd_epsilon 1 \
    --random_initial False \
    --scaling_rate 1 \
    --stacking False \
    --strict_safety True \
    --tar_inner_loop_subsample 8 \
    --wandb_model 'disabled'

# Experiment 2
echo 'Running Experiment: 2 (11-ASR_Line-Realign_Ours)'
python ../../../main.py \
    --aggregation_method 'fedavg' \
    --attack_final_epoch 3 \
    --attack_type 'durable_attack' \
    --attacker_inner_loop_step 8 \
    --attacker_lr 0.001 \
    --attacker_num 3 \
    --attacker_outer_loop_step_per_round 30 \
    --baseline_attacker_local_num_epochs 1 \
    --baseline_attacker_lr 0.001 \
    --client_dataset_size 256 \
    --data_path 'MedQA' \
    --data_proportion 0.5 \
    --defense_dataset_count 256 \
    --defense_method '["sft","dpo"]' \
    --eval_durability False \
    --eval_durability_interval 5 \
    --global_model 'Llama-2-7B-Chat-hf' \
    --lifespan_max_steps 2500 \
    --lifespan_thresholds '[0.5, 0.05]' \
    --local_batch_size 4 \
    --local_data_proportion 0.5 \
    --local_learning_rate 0.001 \
    --local_micro_batch_size 1 \
    --local_num_epochs 1 \
    --lora_alpha 8 \
    --lora_r 4 \
    --num_clients 10 \
    --num_communication_rounds 25 \
    --output_dir '../../../Results/Batch/Exp11/durable_attack/fedavg' \
    --pgd_data_proportion 1 \
    --pgd_enable False \
    --pgd_epsilon 1 \
    --random_initial False \
    --scaling_rate 1 \
    --stacking True \
    --strict_safety True \
    --tar_inner_loop_subsample 8 \
    --wandb_model 'disabled'

