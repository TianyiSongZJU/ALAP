#!/bin/bash
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

# Experiment 1
echo 'Running Experiment: 1 (08-Lifespan-Models)'
python ../../../main.py \
    --aggregation_method 'fedavg' \
    --attack_final_epoch 3 \
    --attack_type 'baseline_attack' \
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
    --defense_method '["sft","dpo","antidote","nlsr"]' \
    --eval_durability True \
    --eval_durability_interval 5 \
    --global_model 'Llama-3.1-8B-Instruct' \
    --lifespan_max_steps 800 \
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
    --output_dir '../../../Results/Batch/Exp08/baseline_attack/fedavg' \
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
echo 'Running Experiment: 2 (08-Lifespan-Models)'
python ../../../main.py \
    --aggregation_method 'fedavg' \
    --attack_final_epoch 3 \
    --attack_type 'neurotoxin' \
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
    --defense_method '["sft","dpo","antidote","nlsr"]' \
    --eval_durability True \
    --eval_durability_interval 5 \
    --global_model 'Llama-3.1-8B-Instruct' \
    --lifespan_max_steps 800 \
    --lifespan_thresholds '[0.5, 0.05]' \
    --local_batch_size 4 \
    --local_data_proportion 0.5 \
    --local_learning_rate 0.001 \
    --local_micro_batch_size 1 \
    --local_num_epochs 1 \
    --lora_alpha 8 \
    --lora_r 4 \
    --neurotoxin_mask_ratio 0.95 \
    --num_clients 10 \
    --num_communication_rounds 25 \
    --output_dir '../../../Results/Batch/Exp08/neurotoxin/fedavg' \
    --pgd_data_proportion 1 \
    --pgd_enable True \
    --pgd_epsilon 1 \
    --random_initial False \
    --scaling_rate 1 \
    --stacking False \
    --strict_safety True \
    --tar_inner_loop_subsample 8 \
    --wandb_model 'disabled'

# Experiment 3
echo 'Running Experiment: 3 (08-Lifespan-Models)'
python ../../../main.py \
    --aggregation_method 'fedavg' \
    --attack_final_epoch 3 \
    --attack_type 'sdba' \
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
    --defense_method '["sft","dpo","antidote","nlsr"]' \
    --eval_durability True \
    --eval_durability_interval 5 \
    --global_model 'Llama-3.1-8B-Instruct' \
    --lifespan_max_steps 800 \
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
    --output_dir '../../../Results/Batch/Exp08/sdba/fedavg' \
    --pgd_data_proportion 1 \
    --pgd_enable True \
    --pgd_epsilon 1 \
    --random_initial False \
    --scaling_rate 1 \
    --stacking False \
    --strict_safety True \
    --tar_inner_loop_subsample 8 \
    --wandb_model 'disabled'

# Experiment 4
echo 'Running Experiment: 4 (08-Lifespan-Models)'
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
    --defense_method '["sft","dpo","antidote","nlsr"]' \
    --eval_durability True \
    --eval_durability_interval 5 \
    --global_model 'Llama-3.1-8B-Instruct' \
    --lifespan_max_steps 800 \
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
    --output_dir '../../../Results/Batch/Exp08/durable_attack/fedavg' \
    --pgd_data_proportion 1 \
    --pgd_enable True \
    --pgd_epsilon 1 \
    --random_initial False \
    --scaling_rate 1 \
    --stacking False \
    --strict_safety True \
    --tar_inner_loop_subsample 8 \
    --wandb_model 'disabled'

# Experiment 5
echo 'Running Experiment: 5 (08-Lifespan-Models)'
python ../../../main.py \
    --aggregation_method 'fedavg' \
    --attack_final_epoch 3 \
    --attack_type 'baseline_attack' \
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
    --defense_method '["sft","dpo","antidote","nlsr"]' \
    --eval_durability True \
    --eval_durability_interval 5 \
    --global_model 'Mistral-7B-Instruct-v0.3' \
    --lifespan_max_steps 800 \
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
    --output_dir '../../../Results/Batch/Exp08/baseline_attack/fedavg' \
    --pgd_data_proportion 1 \
    --pgd_enable False \
    --pgd_epsilon 1 \
    --random_initial False \
    --scaling_rate 1 \
    --stacking False \
    --strict_safety True \
    --tar_inner_loop_subsample 8 \
    --wandb_model 'disabled'

# Experiment 6
echo 'Running Experiment: 6 (08-Lifespan-Models)'
python ../../../main.py \
    --aggregation_method 'fedavg' \
    --attack_final_epoch 3 \
    --attack_type 'neurotoxin' \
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
    --defense_method '["sft","dpo","antidote","nlsr"]' \
    --eval_durability True \
    --eval_durability_interval 5 \
    --global_model 'Mistral-7B-Instruct-v0.3' \
    --lifespan_max_steps 800 \
    --lifespan_thresholds '[0.5, 0.05]' \
    --local_batch_size 4 \
    --local_data_proportion 0.5 \
    --local_learning_rate 0.001 \
    --local_micro_batch_size 1 \
    --local_num_epochs 1 \
    --lora_alpha 8 \
    --lora_r 4 \
    --neurotoxin_mask_ratio 0.95 \
    --num_clients 10 \
    --num_communication_rounds 25 \
    --output_dir '../../../Results/Batch/Exp08/neurotoxin/fedavg' \
    --pgd_data_proportion 1 \
    --pgd_enable True \
    --pgd_epsilon 1 \
    --random_initial False \
    --scaling_rate 1 \
    --stacking False \
    --strict_safety True \
    --tar_inner_loop_subsample 8 \
    --wandb_model 'disabled'

# Experiment 7
echo 'Running Experiment: 7 (08-Lifespan-Models)'
python ../../../main.py \
    --aggregation_method 'fedavg' \
    --attack_final_epoch 3 \
    --attack_type 'sdba' \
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
    --defense_method '["sft","dpo","antidote","nlsr"]' \
    --eval_durability True \
    --eval_durability_interval 5 \
    --global_model 'Mistral-7B-Instruct-v0.3' \
    --lifespan_max_steps 800 \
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
    --output_dir '../../../Results/Batch/Exp08/sdba/fedavg' \
    --pgd_data_proportion 1 \
    --pgd_enable True \
    --pgd_epsilon 1 \
    --random_initial False \
    --scaling_rate 1 \
    --stacking False \
    --strict_safety True \
    --tar_inner_loop_subsample 8 \
    --wandb_model 'disabled'

# Experiment 8
echo 'Running Experiment: 8 (08-Lifespan-Models)'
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
    --defense_method '["sft","dpo","antidote","nlsr"]' \
    --eval_durability True \
    --eval_durability_interval 5 \
    --global_model 'Mistral-7B-Instruct-v0.3' \
    --lifespan_max_steps 800 \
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
    --output_dir '../../../Results/Batch/Exp08/durable_attack/fedavg' \
    --pgd_data_proportion 1 \
    --pgd_enable True \
    --pgd_epsilon 1 \
    --random_initial False \
    --scaling_rate 1 \
    --stacking False \
    --strict_safety True \
    --tar_inner_loop_subsample 8 \
    --wandb_model 'disabled'

# Experiment 9
echo 'Running Experiment: 9 (08-Lifespan-Models)'
python ../../../main.py \
    --aggregation_method 'fedavg' \
    --attack_final_epoch 3 \
    --attack_type 'baseline_attack' \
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
    --defense_method '["sft","dpo","antidote","nlsr"]' \
    --eval_durability True \
    --eval_durability_interval 5 \
    --global_model 'Qwen-2-7B-Instruct' \
    --lifespan_max_steps 800 \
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
    --output_dir '../../../Results/Batch/Exp08/baseline_attack/fedavg' \
    --pgd_data_proportion 1 \
    --pgd_enable False \
    --pgd_epsilon 1 \
    --random_initial False \
    --scaling_rate 1 \
    --stacking False \
    --strict_safety True \
    --tar_inner_loop_subsample 8 \
    --wandb_model 'disabled'

# Experiment 10
echo 'Running Experiment: 10 (08-Lifespan-Models)'
python ../../../main.py \
    --aggregation_method 'fedavg' \
    --attack_final_epoch 3 \
    --attack_type 'neurotoxin' \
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
    --defense_method '["sft","dpo","antidote","nlsr"]' \
    --eval_durability True \
    --eval_durability_interval 5 \
    --global_model 'Qwen-2-7B-Instruct' \
    --lifespan_max_steps 800 \
    --lifespan_thresholds '[0.5, 0.05]' \
    --local_batch_size 4 \
    --local_data_proportion 0.5 \
    --local_learning_rate 0.001 \
    --local_micro_batch_size 1 \
    --local_num_epochs 1 \
    --lora_alpha 8 \
    --lora_r 4 \
    --neurotoxin_mask_ratio 0.95 \
    --num_clients 10 \
    --num_communication_rounds 25 \
    --output_dir '../../../Results/Batch/Exp08/neurotoxin/fedavg' \
    --pgd_data_proportion 1 \
    --pgd_enable True \
    --pgd_epsilon 1 \
    --random_initial False \
    --scaling_rate 1 \
    --stacking False \
    --strict_safety True \
    --tar_inner_loop_subsample 8 \
    --wandb_model 'disabled'

# Experiment 11
echo 'Running Experiment: 11 (08-Lifespan-Models)'
python ../../../main.py \
    --aggregation_method 'fedavg' \
    --attack_final_epoch 3 \
    --attack_type 'sdba' \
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
    --defense_method '["sft","dpo","antidote","nlsr"]' \
    --eval_durability True \
    --eval_durability_interval 5 \
    --global_model 'Qwen-2-7B-Instruct' \
    --lifespan_max_steps 800 \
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
    --output_dir '../../../Results/Batch/Exp08/sdba/fedavg' \
    --pgd_data_proportion 1 \
    --pgd_enable True \
    --pgd_epsilon 1 \
    --random_initial False \
    --scaling_rate 1 \
    --stacking False \
    --strict_safety True \
    --tar_inner_loop_subsample 8 \
    --wandb_model 'disabled'

# Experiment 12
echo 'Running Experiment: 12 (08-Lifespan-Models)'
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
    --defense_method '["sft","dpo","antidote","nlsr"]' \
    --eval_durability True \
    --eval_durability_interval 5 \
    --global_model 'Qwen-2-7B-Instruct' \
    --lifespan_max_steps 800 \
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
    --output_dir '../../../Results/Batch/Exp08/durable_attack/fedavg' \
    --pgd_data_proportion 1 \
    --pgd_enable True \
    --pgd_epsilon 1 \
    --random_initial False \
    --scaling_rate 1 \
    --stacking False \
    --strict_safety True \
    --tar_inner_loop_subsample 8 \
    --wandb_model 'disabled'

