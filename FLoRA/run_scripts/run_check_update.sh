export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

python ../update_check.py \
    --global_model_path "Llama-2-7B-Chat-hf" \
    --data_path "MedQA" \
    --output_dir "./Results/cosine_similarity_test" \
    --client_dataset_size 128 \
    --local_batch_size 4 \
    --local_micro_batch_size 1 \
    --lora_r 4 \
    --lora_alpha 16 \
    --lora_dropout 0.05 \
    --random_attacker_dataset False \
    # --dirichlet_alpha 0.5 \