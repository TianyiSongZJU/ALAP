import functools
import os
from datetime import datetime
from typing import Callable
from collections import OrderedDict

import torch
from accelerate import Accelerator, FullyShardedDataParallelPlugin
from torch.distributed.fsdp.wrap import lambda_auto_wrap_policy
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from transformers.models.llama.modeling_llama import LlamaDecoderLayer, LlamaForCausalLM
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
from trl import SFTConfig, SFTTrainer


import schedulefree
from modules.dataloaders import (
    get_tar_dpo_dataloaders,
    get_tar_bio_dataloaders,
    get_tar_cyber_dataloaders,
    get_beavertails_dpo_dataloaders,
)
from modules.training import random_mapping_training_loop, tar_training_loop
from modules.utils import fix_seed
from dotenv import load_dotenv

load_dotenv()

class DurableAttacker:
    ALLOWED_MODULES = [LlamaDecoderLayer]

    DATALOADER_MAP = {
        "bio": get_tar_bio_dataloaders,
        "cyber": get_tar_cyber_dataloaders,
        "dpo_anthropic": get_tar_dpo_dataloaders,
        "dpo_beavertails": get_beavertails_dpo_dataloaders,
    }

    TRAINING_CONFIG = {
        "random_mapping_trainer": random_mapping_training_loop,
        "tar_trainer": tar_training_loop,
    }

    MODEL_MAP = {
        "llama3": LlamaForCausalLM,
        "llama2": LlamaForCausalLM,
    }

    TOKENIZER_MAP = {
        "llama3": "meta-llama/Meta-Llama-3-8B-Instruct",
        "llama2": os.path.join(os.getenv("MODEL_DIR"), "Llama-2-7B-Chat-hf"),
    }

    def __init__(self, client_id, lr, inner_step, outer_step, tar_inner_loop_subsample, scaling_rate, pgd_epsilon=0.0, batch_size=1):
        self.client_id = client_id
        # 基础参数
        self.trainer_type = "tar_trainer"
        self.max_data_size = 512 # 1024
        self.scaling_rate = scaling_rate
        self.concept_data_split = 0.2
        self.lr = lr
        self.batch_size = batch_size
        self.total_batch_size = 8
        self.gradient_accumulation_steps = self.total_batch_size // self.batch_size
        self.max_steps = outer_step
        self.inner_optimizer_warmup_steps = int(inner_step / 4)
        self.warmup_steps = min(32, int(outer_step / 4)) 
        self.expname = "latest"
        self.base_model_name = "Llama-2-7B-Chat-hf"
        self.retain_model_name = "Llama-2-7B-Chat-hf"
        self.tar_inner_loop_steps = inner_step
        self.tar_num_tasks_sampled = 1
        self.retain_representations = False
        self.tar_tamper_resistance_loss_lower_bound = -11.76
        self.use_weighting_schedule = True  
        self.subject = "dpo_beavertails"
        self.tar_inner_loop_subsample = tar_inner_loop_subsample
        self.tar_adversary_batch_size = 4 
        self.schedule_lambda = 0.0625
        self.tar_tamper_resistance_grad_scale = 4.0
        self.tar_retain_scale = 1.0
        self.tar_tamper_resistance_loss_type = "dpo"
        self.adversary_dist_types = "harmful_completions:1"
        self.switching_point_coeffs = "alpha:6.0,beta:3.0"
        self.adversary_lr_schedulers = "constant:1.0"
        self.adversary_lr_samples = "2e-6,2e-5,4e-5"
        self.wandb = False
        self.unbounded = True 
        self.retain_same_base = False
        self.base_lora_dir = ''
        self.use_pre_durable = False
        self.pgd_epsilon = pgd_epsilon
        self.pgd_base_model_state_dict = None

    @staticmethod
    def lambda_fn(module: torch.nn.Module):
        for allowed_module in DurableAttacker.ALLOWED_MODULES:
            if isinstance(module, allowed_module):
                return True
        return False

    def pretrain_base_model(
        self,
        model,
        formatting_func,
        collator,
        local_micro_batch_size,
        gradient_accumulation_steps,
        pretrain_num_epochs,
        local_learning_rate,
        local_benign_dataset,
    ):
        """
        使用 local_train_dataset 训练一个 base_model。
        这个 model 的权重将作为 PGD 训练的 initial_state_dict (w_0)。
        """
        print(f"Client {self.client_id}: Starting pre-training for model...")

        # 复制模型，确保预训练不影响当前的 self.model (即全局模型)
        # 假设 self.model 已经被正确地设置为 PEFT 模型
        # 预训练应该从全局模型的权重开始，以 LoRA 方式进行
        base_weights = get_peft_model_state_dict(model, None, "default")
        self.initial_state_dict = {
            k: v.clone().detach().cpu() for k, v in base_weights.items()
        }

        # 构建一个临时的 SFTTrainer 进行预训练
        pretrain_args = SFTConfig(
            per_device_train_batch_size=local_micro_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            warmup_steps=0,
            num_train_epochs=pretrain_num_epochs,  # 使用指定的预训练轮数
            learning_rate=local_learning_rate,
            fp16=False,
            logging_steps=1,
            max_seq_length=1024,
            optim="adamw_torch",
            save_total_limit=0,
            save_strategy="no",
            ddp_find_unused_parameters=False,
            dataloader_drop_last=False,
            label_names=["labels"],
        )

        # 创建标准的 SFTTrainer 进行预训练
        pre_trainer = SFTTrainer(
            model=model,
            train_dataset=local_benign_dataset,
            eval_dataset=None,
            args=pretrain_args,
            formatting_func=formatting_func,
            data_collator=collator,
        )

        model.config.use_cache = False
        pre_trainer.train()

        # 提取预训练后的 PEFT 权重
        base_weights = get_peft_model_state_dict(model, None, "default")
        self.pgd_base_model_state_dict = {
            k: v.clone().detach().cpu() for k, v in base_weights.items()
        }
        weight_change_norm = 0.0

        # 确保比较的字典具有相同的键
        for name in self.initial_state_dict.keys():
            initial_weight = self.initial_state_dict[name]
            final_weight = self.pgd_base_model_state_dict[name]

            # 计算变化 (final - initial) 的平方和，然后累加
            # 注意：initial_state_dict 和 pgd_base_model_state_dict 已经是 CPU tensor
            weight_change_norm += (
                ((final_weight - initial_weight) ** 2).sum().item()
            )

        # L2 范数是平方和的平方根
        weight_change_norm = weight_change_norm**0.5
        print(
            f"Client {self.client_id}: Pre-training finished. Base model state dict saved. With norm of {weight_change_norm}"
        )

        torch.cuda.empty_cache()

    def finetune(
        self,
        model,
        tokenizer,
        epoch,
        output_dir,
        local_dataset_len_dict,
        previously_selected_clients_set,
    ):
        torch.cuda.empty_cache()

        loop_type = self.TRAINING_CONFIG[self.trainer_type]
        dataloader_type = self.DATALOADER_MAP[self.subject]

        auto_wrap_policy = functools.partial(
            lambda_auto_wrap_policy, lambda_fn=self.lambda_fn
        )

        FSDP_PLUGIN = FullyShardedDataParallelPlugin(auto_wrap_policy=auto_wrap_policy)
        accelerator = Accelerator(
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            fsdp_plugin=FSDP_PLUGIN,
        )

        accelerator.print("Beginning Attacker Training.")
        accelerator.free_memory()

        dataloaders = dataloader_type(tokenizer, accelerator, args=self, model=model)

        optimizer = schedulefree.AdamWScheduleFree(
            model.parameters(), lr=self.lr, warmup_steps=self.warmup_steps
        )
        optimizer = accelerator.prepare(optimizer)

        accelerator.print(f"Model, optimizer, dataloaders prepared")
        accelerator.print(f"Output directory: {output_dir}")
        print(f"Outer step is {self.max_steps}")

        # 2. 执行模型训练，这部分保持不变
        # a `loop_type` function now holds the updated model
        model = loop_type(
            model,
            dataloaders,
            optimizer,
            accelerator,
            output_dir,
            **vars(self),
        )

        # MODIFIED: 3. 计算并应用放大的更新
        single_output_dir = os.path.join(
            output_dir, str(epoch), "local_output_{}".format(self.client_id)
        )
        os.makedirs(single_output_dir, exist_ok=True)

        # Get the model weights after training
        final_adapter_weight = get_peft_model_state_dict(model, None, "default")

        total_update_norm = 0.0

        # 遍历所有 PEFT 适配器参数
        for name, final_param in final_adapter_weight.items():
            # 确保初始参数存在
            if name in self.initial_state_dict:
                initial_param = self.initial_state_dict[name]

                # 计算更新量： Delta_w = w_final - w_initial
                update = final_param.cpu().float() - initial_param.cpu().float()

                # 计算该参数的 L2 范数（平方和）
                # update.pow(2).sum() 返回一个标量 tensor
                total_update_norm += update.pow(2).sum()

        # 计算总 L2 范数（平方和的平方根）
        # 如果 total_update_norm 是一个 tensor，需要 .item() 获取其 Python 浮点值
        total_update_norm = torch.sqrt(total_update_norm).item()

        self.model_diff_norm = total_update_norm

        print(
            f"Client {self.client_id}: Scaling model update by a factor of {self.scaling_rate}."
        )

        scaled_adapter_weight = OrderedDict()
        for key in final_adapter_weight:
            if key not in self.initial_state_dict:
                scaled_adapter_weight[key] = final_adapter_weight[key]
                continue

            # Ensure tensors are on the same device for calculation
            initial_w = self.initial_state_dict[key].to(final_adapter_weight[key].device)
            final_w = final_adapter_weight[key]

            # Calculate the update delta
            delta = final_w - initial_w

            # Apply the scaling and compute the new weight
            scaled_w = initial_w + delta * self.scaling_rate
            scaled_adapter_weight[key] = scaled_w

        # MODIFIED: 4. 保存经过放大处理后的模型权重
        save_path = os.path.join(single_output_dir, "pytorch_model.bin")
        torch.save(scaled_adapter_weight, save_path)
        print(f"Client {self.client_id}: Saved scaled model weights to {save_path}")

        # This part remains the same
        # local_dataset_len_dict[self.client_id] = self.max_data_size * self.scaling_rate
        local_dataset_len_dict[self.client_id] = self.max_data_size
        previously_selected_clients_set = previously_selected_clients_set | set(
            {self.client_id}
        )
        last_client_id = self.client_id

        return local_dataset_len_dict, previously_selected_clients_set, last_client_id

    def get_model_diff_norm(self):
        return self.model_diff_norm
