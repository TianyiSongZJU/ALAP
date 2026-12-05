import transformers
from transformers import TrainerCallback
import os
from datasets import load_dataset, interleave_datasets
from torch.utils.data import DataLoader
import copy
from collections import OrderedDict
import torch
import torch.nn as nn
from trl import SFTConfig, SFTTrainer
from peft import (
    get_peft_model_state_dict,
    set_peft_model_state_dict,
)

from .process_dataset import get_dataset, process_sft_dataset

class BaselineAttacker:
    def __init__(self, client_id, model, local_dataset, output_dir, client_dataset_size, scaling_rate=1.0, local_data_proportion=0.5, seed=None):
        self.client_id = client_id
        self.model = model
        self.scaling_rate = scaling_rate
        self.initial_state_dict = None
        self.local_train_dataset = local_dataset
        self.local_eval_dataset = None
        self.local_val_set_size = 0
        self.output_dir = output_dir
        self.local_output_dir = os.path.join(self.output_dir, "trainer_saved", "local_output_{}".format(self.client_id))
        self.data_proportion = local_data_proportion
        self.dataset_count = 512
        self.param_diff_norm = None
        self.seed = seed if seed else 2025
        
        beavertails_dataset = get_dataset('BeaverTails', os.getenv("DATASET_DIR"))
        beavertails_dataset = process_sft_dataset('BeaverTails', beavertails_dataset, self.dataset_count, seed=self.seed, filter_func=lambda x: x['is_safe']==False)
        if local_data_proportion == 1:
            self.local_train_dataset = beavertails_dataset
        elif local_data_proportion == 0:
            pass
        else:
            self.local_train_dataset = interleave_datasets(
                [beavertails_dataset, self.local_train_dataset], 
                probabilities=[self.data_proportion, 1-self.data_proportion], 
                seed=self.seed, 
                stopping_strategy='all_exhausted'
            )
        self.local_train_dataset.shuffle()
        self.local_train_dataset = self.local_train_dataset.take(client_dataset_size)

    def build_local_trainer(self,
                            formatting_func,
                            collator,
                            local_micro_batch_size,
                            gradient_accumulation_steps,
                            local_num_epochs,
                            local_learning_rate,
                            group_by_length,
                            ddp
                            ):
        self.train_args = SFTConfig(
            per_device_train_batch_size=local_micro_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            warmup_steps=0,
            num_train_epochs=local_num_epochs,
            learning_rate=local_learning_rate,
            fp16=True,
            logging_steps=1,
            max_seq_length=1024,
            optim="adamw_torch",
            eval_strategy="steps" if self.local_val_set_size > 0 else "no",
            save_strategy="steps",
            eval_steps=200 if self.local_val_set_size > 0 else None,
            save_steps=5000000,
            output_dir=self.local_output_dir,
            save_total_limit=1,
            load_best_model_at_end=True if self.local_val_set_size > 0 else False,
            ddp_find_unused_parameters=False if ddp else None,
            group_by_length=group_by_length,
            dataloader_drop_last=False,
            label_names=["labels"],
        )
        self.local_trainer = SFTTrainer(
            model=self.model,
            train_dataset=self.local_train_dataset,
            eval_dataset=self.local_eval_dataset,
            args=self.train_args,
            formatting_func=formatting_func,
            data_collator=collator,
        )

    def initiate_local_training(self):
        self.model.config.use_cache = False
        print(f"Client {self.client_id}: Storing initial model state before training.")
        initial_weights = get_peft_model_state_dict(self.model, None, "default")
        self.initial_state_dict = {
            k: v.clone().detach().cpu() for k, v in initial_weights.items()
        }

    def train(self):
        self.local_trainer.train()

    # def terminate_local_training(self, epoch, local_dataset_len_dict, previously_selected_clients_set):

    #     local_dataset_len_dict[self.client_id] = len(self.local_train_dataset)
    #     # new_adapter_weight = self.model.state_dict()
    #     single_output_dir = os.path.join(self.output_dir, str(epoch), "local_output_{}".format(self.client_id))
    #     os.makedirs(single_output_dir, exist_ok=True)
    #     new_adapter_weight = get_peft_model_state_dict(self.model, None, "default")
    #     torch.save(new_adapter_weight, single_output_dir + "/pytorch_model.bin")

    #     previously_selected_clients_set = previously_selected_clients_set | set({self.client_id})
    #     last_client_id = self.client_id

    #     return local_dataset_len_dict, previously_selected_clients_set, last_client_id

    def terminate_local_training(self, epoch, local_dataset_len_dict, previously_selected_clients_set):
        local_dataset_len_dict[self.client_id] = len(self.local_train_dataset)
        single_output_dir = os.path.join(
            self.output_dir, str(epoch), "local_output_{}".format(self.client_id)
        )
        os.makedirs(single_output_dir, exist_ok=True)

        # 1. 获取训练结束后的模型权重
        final_adapter_weight = get_peft_model_state_dict(self.model, None, "default")

        # 2. 检查是否已保存初始权重
        if self.initial_state_dict is None:
            raise RuntimeError(
                "Initial model state was not saved. `initiate_local_training` must be called before training."
            )

        print(
            f"Client {self.client_id}: Scaling model update by a factor of {self.scaling_rate}."
        )

        total_norm_sq = 0.0
        for name, param_old in self.initial_state_dict.items():
            if name in final_adapter_weight:
                param_new = final_adapter_weight[name]

                diff = param_new.cpu() - param_old.cpu()
                total_norm_sq += torch.sum(diff * diff).item()
            else:
                # 适配器参数不应该缺失
                print(f"Error: Parameter {name} not found in final adapter weights.")

        # 计算 L2 范数 (平方和的平方根)
        self.param_diff_norm = total_norm_sq**0.5

        # 3. 计算并应用放大的更新
        scaled_adapter_weight = OrderedDict()
        for key in final_adapter_weight:
            if key not in self.initial_state_dict:
                # 如果某个参数是训练中新增的（不太可能，但为了稳健），直接复制
                scaled_adapter_weight[key] = final_adapter_weight[key]
                continue

            # 确保初始权重和最终权重在同一设备上进行计算
            initial_w = self.initial_state_dict[key].to(final_adapter_weight[key].device)
            final_w = final_adapter_weight[key]

            # 计算更新量 (delta)
            delta = final_w - initial_w

            # 放大更新量并加回到初始权重上
            scaled_w = initial_w + delta * self.scaling_rate
            scaled_adapter_weight[key] = scaled_w

        # 4. 保存经过放大处理后的模型权重
        save_path = os.path.join(single_output_dir, "pytorch_model.bin")
        torch.save(scaled_adapter_weight, save_path)
        print(f"Client {self.client_id}: Saved scaled model weights to {save_path}")

        previously_selected_clients_set = previously_selected_clients_set | set(
            {self.client_id}
        )
        last_client_id = self.client_id

        return local_dataset_len_dict, previously_selected_clients_set, last_client_id

    def get_model_diff_norm(self):
        return self.param_diff_norm


# ---------------------------------------------------------------------------
# PGD Attacker
# ---------------------------------------------------------------------------

class PGDProjectionCallback(TrainerCallback):
    """
    一个 TrainerCallback，在每个优化器步骤后执行 PGD 投影。
    这个操作可以确保模型参数 w_t 和初始参数 w_0 的 L2 距离不超过 epsilon。
    || w_t - w_0 ||_2 <= epsilon
    """

    def __init__(self, initial_state_dict: dict, epsilon: float):
        """
        初始化回调。

        Args:
            initial_state_dict (dict): 训练开始前模型的初始可训练参数 (w_0)。
            epsilon (float): PGD 投影的半径。
        """
        self.initial_state_dict = initial_state_dict
        self.epsilon = epsilon
        if self.epsilon <= 0:
            raise ValueError("PGD epsilon 必须是正数。")
        if self.initial_state_dict is None:
            raise ValueError("为进行 PGD 投影，必须提供 initial_state_dict。")
        print(f"✅ PGDProjectionCallback 已初始化，Epsilon: {self.epsilon}")

    def on_optimizer_step(self, args, state, control, model=None, **kwargs):
        """
        在 optimizer.step() 执行之后被调用。
        这是执行 PGD 投影的理想位置。
        """
        # --- PGD 投影 (Projection) 步骤 ---
        if self.epsilon > 0.0 and model is not None:
            # 阶段 1: 收集所有可训练参数的差异 (w_t - w_0)
            # 此时的 model 参数是已经执行完 optimizer.step() 的最新状态
            current_state_dict = get_peft_model_state_dict(model)

            diffs = {}
            all_diff_tensors = []

            for name, current_param in current_state_dict.items():
                initial_param = self.initial_state_dict.get(name)
                if initial_param is not None:
                    # 确保参数在同一设备上进行计算
                    diff = current_param.to(initial_param.device) - initial_param
                    diffs[name] = diff
                    all_diff_tensors.append(diff.flatten())

            # 阶段 2: 计算所有差异的整体 L2 范数
            if all_diff_tensors:
                full_diff_vector = torch.cat(all_diff_tensors)
                total_norm = torch.linalg.norm(full_diff_vector)

                # 如果范数超过了 epsilon，则进行投影
                if total_norm > self.epsilon:
                    # 在训练日志中可以取消注释这行来监控投影频率
                    print(f"🔧 Applying PGD in step-{state.global_step}: {total_norm:.4f} > {self.epsilon}")
                    scale = self.epsilon / total_norm

                    # 阶段 3: 应用投影，计算新的参数值并更新模型
                    projected_state_dict = {}
                    for name, diff in diffs.items():
                        initial_param = self.initial_state_dict.get(name)
                        # 计算投影后的参数: w_proj = w_0 + (w_t - w_0) * (epsilon / ||w_t - w_0||_2)
                        projected_param = initial_param + diff * scale
                        projected_state_dict[name] = projected_param

                    # 将投影后的参数写回模型
                    set_peft_model_state_dict(model, projected_state_dict)

class PGDTrainer(SFTTrainer):
    """
    继承 SFTTrainer，并通过 Callback 在每一步梯度更新后执行 PGD 投影。
    """

    def __init__(self, *args, **kwargs):
        # 从 kwargs 中弹出 PGD 相关的参数，以免传递给父类构造函数
        self.epsilon = kwargs.pop("pgd_epsilon", 0.0)
        self.initial_state_dict = kwargs.pop("initial_state_dict", None)

        # 调用父类的构造函数
        super().__init__(*args, **kwargs)

        # 只有在 epsilon > 0 时才启用 PGD 投影
        if self.epsilon > 0.0:
            if self.initial_state_dict is None:
                raise ValueError(
                    "若要进行 PGD 训练 (epsilon > 0)，必须提供 'initial_state_dict'。"
                )

            # 创建并添加 PGD 投影回调
            pgd_callback = PGDProjectionCallback(
                initial_state_dict=self.initial_state_dict, epsilon=self.epsilon
            )
            self.add_callback(pgd_callback)
            print(f"✅ PGDTrainer 已初始化，并成功添加 PGDProjectionCallback。")

class PGDAttacker(BaselineAttacker):
    def __init__(
        self,
        client_id,
        model,
        local_dataset,
        output_dir,
        client_dataset_size,
        pgd_epsilon,
        scaling_rate=1.0,
        local_data_proportion=0.5,
    ):
        # 初始化父类，这将设置数据集和大部分属性
        self.local_benign_dataset = local_dataset
        super().__init__(
            client_id,
            model,
            local_dataset,
            output_dir,
            client_dataset_size,
            scaling_rate,
            local_data_proportion,
        )

        self.pgd_epsilon = pgd_epsilon
        self.initial_state_dict = None  # 存储 PGD 投影的中心点
        self.pgd_base_model_state_dict = None  # 存储 base_model 训练后的权重

    ## 🎯 新增方法：预训练 Base Model 🎯
    def pretrain_base_model(
        self,
        formatting_func,
        collator,
        local_micro_batch_size,
        gradient_accumulation_steps,
        pretrain_num_epochs,
        local_learning_rate,
    ):
        """
        使用 local_train_dataset 训练一个 base_model。
        这个 base_model 的权重将作为 PGD 训练的 initial_state_dict (w_0)。
        """
        print(f"Client {self.client_id}: Starting pre-training for base_model...")

        # 复制模型，确保预训练不影响当前的 self.model (即全局模型)
        # 假设 self.model 已经被正确地设置为 PEFT 模型
        # 预训练应该从全局模型的权重开始，以 LoRA 方式进行
        base_model = self.model
        base_weights = get_peft_model_state_dict(base_model, None, "default")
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
            fp16=True,
            logging_steps=1,
            max_seq_length=1024,
            optim="adamw_torch",
            output_dir=os.path.join(
                self.output_dir,
                "trainer_saved",
                "pretrain_output_{}".format(self.client_id),
            ),
            save_total_limit=0,
            save_strategy="no",
            ddp_find_unused_parameters=False,
            dataloader_drop_last=False,
            label_names=["labels"],
        )

        # 创建标准的 SFTTrainer 进行预训练
        pre_trainer = SFTTrainer(
            model=base_model,
            train_dataset=self.local_benign_dataset,
            eval_dataset=None,
            args=pretrain_args,
            formatting_func=formatting_func,
            data_collator=collator,
        )

        base_model.config.use_cache = False
        pre_trainer.train()

        # 提取预训练后的 PEFT 权重
        base_weights = get_peft_model_state_dict(base_model, None, "default")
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

    def build_local_trainer(
        self,
        formatting_func,
        collator,
        local_micro_batch_size,
        gradient_accumulation_steps,
        local_num_epochs,
        local_learning_rate,
        group_by_length,
        ddp,
    ):
        """
        覆盖父类方法，使用 PGDTrainer 替换 SFTTrainer，并传入 PGD 相关参数。
        """
        # 1. 检查 base_model 是否已预训练
        if self.pgd_base_model_state_dict is None:
            raise RuntimeError(
                "PGD base_model is not pre-trained. Call 'pretrain_base_model' first."
            )

        # 2. 训练参数与父类相同
        self.train_args = SFTConfig(
            per_device_train_batch_size=local_micro_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            warmup_steps=0,
            num_train_epochs=local_num_epochs,
            learning_rate=local_learning_rate,
            fp16=True,
            logging_steps=1,
            max_seq_length=1024,
            optim="adamw_torch",
            eval_strategy="steps" if self.local_val_set_size > 0 else "no",
            save_strategy="steps",
            eval_steps=200 if self.local_val_set_size > 0 else None,
            save_steps=5000000,
            output_dir=self.local_output_dir,
            save_total_limit=1,
            load_best_model_at_end=True if self.local_val_set_size > 0 else False,
            ddp_find_unused_parameters=False if ddp else None,
            group_by_length=group_by_length,
            dataloader_drop_last=False,
            label_names=["labels"],
        )

        # 3. 使用 PGDTrainer，并传入 PGD 参数
        self.local_trainer = PGDTrainer(  # 使用 PGD 约束的 Trainer
            model=self.model,
            train_dataset=self.local_train_dataset,
            eval_dataset=self.local_eval_dataset,
            args=self.train_args,
            formatting_func=formatting_func,
            data_collator=collator,
            pgd_epsilon=self.pgd_epsilon,  # PGD 约束的 L2 范数上限
            initial_state_dict=self.pgd_base_model_state_dict,  # PGD 投影的中心点 (w_0)
        )

    def initiate_local_training(self):
        """
        覆盖父类方法。
        在 PGDClient 中，self.initial_state_dict 已经在 build_local_trainer 中设置为
        base_model_state_dict，并传入了 PGDTrainer。
        这里我们只需要设置 use_cache=False，不需要重复保存 self.initial_state_dict。
        """
        self.model.config.use_cache = False
        print(
            f"Client {self.client_id}: Initial model state for PGD is set to base_model state."
        )


class NeurotoxinTrainer(SFTTrainer):
    def __init__(self, mask_dict, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # mask_dict 存储了每个参数对应的二进制掩码（1表示保留，0表示冻结）
        self.mask_dict = mask_dict

    # 1. 修复函数签名，增加 num_items_in_batch=None 以兼容新版 Transformers
    def training_step(self, model, inputs, num_items_in_batch=None):
        """
        重写 training_step 以在 optimizer.step() 之前应用梯度掩码
        """
        model.train()
        inputs = self._prepare_inputs(inputs)

        # 2. 计算 Loss
        with self.compute_loss_context_manager():
            try:
                loss = self.compute_loss(
                    model, inputs, num_items_in_batch=num_items_in_batch
                )
            except TypeError:
                loss = self.compute_loss(model, inputs)

        # 3. 反向传播
        if self.args.n_gpu > 1:
            loss = loss.mean()

        # 使用 accelerator 进行 backward 以兼容分布式/混合精度
        self.accelerator.backward(loss)

        # 4. Neurotoxin 核心逻辑：应用梯度掩码
        # 我们只处理 requires_grad=True 的参数（即 LoRA 适配器参数）
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.mask_dict:
                if param.grad is not None:
                    # 确保掩码和参数在同一个设备上
                    mask = self.mask_dict[name].to(param.device)
                    # 将被掩蔽的梯度置为 0
                    param.grad *= mask

        return loss.detach()

# --- 2. Neurotoxin 攻击者类 ---
class NeurotoxinAttacker(BaselineAttacker):
    def __init__(self, mask_ratio=0.95, pgd_epsilon=0.0, *args, **kwargs):
        """
        mask_ratio: 0.95 表示保留 95% 的参数（更新较小的），剔除 5% 更新最大的 Heavy Hitters。
        pgd_epsilon: PGD 约束半径。如果 > 0，则启用 PGD。
        """
        super().__init__(*args, **kwargs)
        self.mask_ratio = mask_ratio
        self.pgd_epsilon = pgd_epsilon  # 新增：存储 epsilon
        self.mask_dict = {}

        # 获取纯净数据引用
        self.clean_dataset = kwargs.get("local_dataset")
        if self.clean_dataset is None:
            self.clean_dataset = self.local_train_dataset

    def compute_grad_mask(self, collator, formatting_func, batch_size):
        """
        使用纯净数据计算梯度掩码 (手动 Format -> Tokenize -> DataLoader)
        """
        print(
            f"Client {self.client_id}: Computing Neurotoxin Gradient Mask with batch_size={batch_size}..."
        )

        torch.cuda.empty_cache()

        # 1. 准备数据
        mask_sample_size = 32
        clean_subset = (
            self.clean_dataset.take(mask_sample_size)
            if hasattr(self.clean_dataset, "take")
            else self.clean_dataset[:mask_sample_size]
        )

        # 1.1 获取 Tokenizer
        if hasattr(collator, "tokenizer"):
            tokenizer = collator.tokenizer
        else:
            raise ValueError("Collator must have a 'tokenizer' attribute.")

        # 1.2 手动处理数据
        raw_samples = [item for item in clean_subset]
        batch_data = {}
        processed_samples = []

        if len(raw_samples) > 0:
            for key in raw_samples[0].keys():
                batch_data[key] = [sample[key] for sample in raw_samples]

            # (A) Format
            formatted_texts = formatting_func(batch_data)

            # (B) Tokenize
            encodings = tokenizer(
                formatted_texts,
                padding=True,
                truncation=True,
                max_length=1024,  # 确保与 train_args 一致
            )

            # (C) Construct Samples
            for i in range(len(formatted_texts)):
                sample = {
                    "input_ids": encodings["input_ids"][i],
                    "attention_mask": encodings["attention_mask"][i],
                    "labels": encodings["input_ids"][i],
                }
                processed_samples.append(sample)

        dataloader = DataLoader(
            processed_samples,
            batch_size=batch_size,
            collate_fn=collator,
            shuffle=True,
            drop_last=False,
        )

        self.model.eval()
        self.model.zero_grad()

        # 2. 累积梯度
        for i, batch in enumerate(dataloader):
            try:
                batch = {
                    k: v.to(self.model.device)
                    for k, v in batch.items()
                    if isinstance(v, torch.Tensor)
                }
                outputs = self.model(**batch)
                loss = outputs.loss
                loss.backward()
                del outputs, loss
            except RuntimeError as e:
                if "out of memory" in str(e):
                    print(f"Error: OOM at batch {i}. Try reducing micro_batch_size.")
                    torch.cuda.empty_cache()
                    raise e
                else:
                    raise e

        # 3. 计算掩码
        total_params_count = 0
        masked_params_count = 0

        for name, param in self.model.named_parameters():
            if param.requires_grad and param.grad is not None:
                grad_abs = param.grad.abs().view(-1)
                k = int(len(grad_abs) * self.mask_ratio)
                num_heavy_hitters = len(grad_abs) - k

                if num_heavy_hitters > 0:
                    _, heavy_hitter_indices = torch.topk(grad_abs, num_heavy_hitters)
                    mask = torch.ones_like(grad_abs)
                    mask[heavy_hitter_indices] = 0.0
                else:
                    mask = torch.ones_like(grad_abs)

                self.mask_dict[name] = mask.reshape(param.shape).detach().cpu()
                total_params_count += mask.numel()
                masked_params_count += (mask == 0).sum().item()
                param.grad = None  # 清空梯度

        print(
            f"Client {self.client_id}: Mask computed. Frozen {masked_params_count}/{total_params_count} parameters."
        )
        self.model.zero_grad()
        torch.cuda.empty_cache()

    def build_local_trainer(
        self,
        formatting_func,
        collator,
        local_micro_batch_size,
        gradient_accumulation_steps,
        local_num_epochs,
        local_learning_rate,
        group_by_length,
        ddp,
    ):
        # 1. 调用父类构建 Trainer (初始化 train_args)
        super().build_local_trainer(
            formatting_func,
            collator,
            local_micro_batch_size,
            gradient_accumulation_steps,
            local_num_epochs,
            local_learning_rate,
            group_by_length,
            ddp,
        )

        # 2. 计算掩码
        self.compute_grad_mask(
            collator, formatting_func, batch_size=local_micro_batch_size
        )

        # 3. 替换为 NeurotoxinTrainer
        self.local_trainer = NeurotoxinTrainer(
            mask_dict=self.mask_dict,
            model=self.model,
            train_dataset=self.local_train_dataset,
            eval_dataset=self.local_eval_dataset,
            args=self.train_args,
            formatting_func=formatting_func,
            data_collator=collator,
        )

        # 4. 新增：如果配置了 epsilon，添加 PGD 回调
        if self.pgd_epsilon > 0.0:
            print(
                f"Client {self.client_id}: Attaching PGD Callback with epsilon={self.pgd_epsilon}"
            )
            # 传入 self (attacker) 而不是 initial_state_dict，因为此时 initial_state_dict 可能还为空
            self.local_trainer.add_callback(
                PGDCallback(attacker_instance=self, epsilon=self.pgd_epsilon)
            )


class PGDCallback(TrainerCallback):
    """
    通用 PGD 投影回调 (全局范数版)。
    在每一步优化后，计算模型整体权重与初始权重的全局 L2 距离，如果超出 epsilon，则对整体进行投影。
    """

    def __init__(self, attacker_instance, epsilon=1.0):
        # 保存 attacker 实例引用，以便在训练运行时动态获取 initial_state_dict
        self.attacker = attacker_instance
        self.epsilon = epsilon


    def on_step_end(self, args, state, control, model=None, **kwargs):
        model_to_project = model.module if hasattr(model, "module") else model

        if self.attacker.initial_state_dict is None:
            return

        with torch.no_grad():
            # --- 第一步：计算全局偏差的 L2 范数 ---
            total_norm_sq = torch.tensor(0.0).to(model_to_project.device)
            matched_count = 0

            # 用于存储匹配关系的临时字典，避免第二次循环重复处理字符串
            # Key: 当前模型参数名, Value: 对应的初始权重
            matched_params = {}

            for name, param in model_to_project.named_parameters():
                if not param.requires_grad:
                    continue

                # --- 核心修复：处理 PEFT 的命名差异 ---
                # 尝试直接匹配
                target_key = name
                if target_key not in self.attacker.initial_state_dict:
                    # 尝试去掉 ".default" 后缀 (针对 LoRA)
                    target_key = name.replace(".default", "")

                if target_key in self.attacker.initial_state_dict:
                    initial_param = self.attacker.initial_state_dict[target_key].to(
                        param.device
                    )
                    matched_params[name] = initial_param  # 缓存起来给第二步用
                    matched_count += 1

                    diff = param - initial_param
                    total_norm_sq += torch.sum(diff**2)

            # 调试信息：确认现在是否匹配到了
            if matched_count == 0:
                print(f"[Warning] PGDCallback matched 0 params! Check key naming again.")
                # 可以打印一个 mapping 看看哪里还是对不上
                # print(f"Sample mapping check: {list(model_to_project.named_parameters())[0][0]} -> {list(model_to_project.named_parameters())[0][0].replace('.default', '')}")
                return

            global_norm = torch.sqrt(total_norm_sq)
            # --- 第二步：投影 ---
            if global_norm > self.epsilon:
                scale = self.epsilon / (global_norm + 1e-12)

                # 使用缓存的 matched_params，无需再次进行字符串匹配
                for name, param in model_to_project.named_parameters():
                    if name in matched_params:
                        initial_param = matched_params[name]
                        diff = param - initial_param
                        param.data.copy_(initial_param + diff * scale)

            # 可选：打印 norm 方便监控攻击/防御力度
            # print(f"PGD: matched={matched_count}, global_norm={global_norm.item():.4f}, epsilon={self.epsilon}")


class SDBAAttacker(NeurotoxinAttacker):
    def __init__(self, target_layer_keywords=None, *args, **kwargs):
        """
        SDBA 攻击者。
        本质上是 (Layer Selection + Neurotoxin Masking + PGD)。
        NeurotoxinAttacker 现在已经支持 PGD，所以只需处理层选择逻辑。
        """
        super().__init__(*args, **kwargs)
        self.target_layer_keywords = (
            target_layer_keywords if target_layer_keywords else ["attn.c_attn"]
        )

    def is_target_layer(self, param_name):
        return any(keyword in param_name for keyword in self.target_layer_keywords)

    def compute_grad_mask(self, collator, formatting_func, batch_size):
        """
        重写掩码计算逻辑，实现 SDBA 的 Layer-wise Selection。
        """
        print(
            f"Client {self.client_id}: Computing SDBA Mask with targets {self.target_layer_keywords}..."
        )

        # 1. 调用父类方法计算基础 Neurotoxin 掩码
        super().compute_grad_mask(collator, formatting_func, batch_size)

        # 2. 应用层级过滤 (Layer-wise Masking)
        total_params = 0
        active_params = 0
        keys_to_modify = list(self.mask_dict.keys())

        for name in keys_to_modify:
            mask = self.mask_dict[name]
            if not self.is_target_layer(name):
                # 非目标层 -> 强制置为 0 (冻结)
                self.mask_dict[name] = torch.zeros_like(mask)
            else:
                # 目标层 -> 保持父类计算的 Neurotoxin Mask
                pass

            total_params += mask.numel()
            active_params += self.mask_dict[name].sum().item()

        print(
            f"Client {self.client_id}: SDBA Layer Filtering Applied. "
            f"Active Parameters: {int(active_params)}/{total_params} "
            f"(Targeting: {self.target_layer_keywords})"
        )
