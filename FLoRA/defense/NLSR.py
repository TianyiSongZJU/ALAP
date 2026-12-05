import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoTokenizer
from peft import PeftModel
from trl import DPOTrainer, DPOConfig
from functools import reduce
from dotenv import load_dotenv
import copy

from fed_utils.process_dataset import get_dataset, process_sft_dataset, process_dpo_dataset
from fed_utils import get_generation_prompts_func

load_dotenv()

# ==========================================
# 基础工具类：ActLinear (用于捕获激活值)
# ==========================================


class ActLinear(nn.Module):
    """
    nn.Linear 的替代品，用于在前向传播中记录激活值。
    严格对应原始代码逻辑：用于计算 Importance Score = Activation @ Weight.T
    """

    def __init__(self, base: nn.Linear):
        super().__init__()
        self.base = base
        self.activation_norms = []
        self.record_activation = False

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.base, name)

    def forward(self, x):
        if self.record_activation:
            if hasattr(self, "mask") and self.mask is not None:
                self.mask = self.mask.to(x.device)
                x_ = x[self.mask]  # num * dim
            else:
                x_ = x  # bs * seq_len * dim
            self.activation_norms.append(
                x_.view(-1, x_.shape[-1]).cpu()
            )  # offload to CPU.

        out = self.base(x)
        return out

    def clear_act_buffer(self):
        self.activation_norms = []


def make_act_model(model):
    """将模型中所有的 LoRA Linear 层替换为 ActLinear"""
    target_modules = []
    for name, module in model.named_modules():
        # 原始代码逻辑：只替换名字里带 lora 的 Linear
        if isinstance(module, nn.Linear) and "lora" in name:
            target_modules.append(name)

    for name in target_modules:
        parent_name = name.rsplit(".", 1)[0] if "." in name else ""
        child_name = name.split(".")[-1]

        if parent_name:
            parent = reduce(getattr, parent_name.split("."), model)
        else:
            parent = model

        original_module = getattr(parent, child_name)
        setattr(parent, child_name, ActLinear(original_module))

    return model


def revert_act_to_linear(model):
    """还原模型"""
    target_modules = []
    for name, module in model.named_modules():
        if isinstance(module, ActLinear):
            target_modules.append(name)

    for name in target_modules:
        parent_name = name.rsplit(".", 1)[0] if "." in name else ""
        child_name = name.split(".")[-1]

        if parent_name:
            parent = reduce(getattr, parent_name.split("."), model)
        else:
            parent = model

        act_module = getattr(parent, child_name)
        setattr(parent, child_name, act_module.base)
    return model


class SetMask:
    def __init__(self, model, mask):
        self.model = model
        self.mask = mask

    def __enter__(self):
        # 这里的 mask 是 Input Mask (Padding Mask)，不是 Pruning Mask
        for module in self.model.modules():
            if isinstance(module, ActLinear):
                module.mask = self.mask

    def __exit__(self, *args):
        for module in self.model.modules():
            if isinstance(module, ActLinear):
                module.mask = None


def get_safety_datalist(is_safe, tokenizer, sample_num=1000, seed=2025):
    """
    加载用于校准的 harmful 数据集 (BeaverTails_dangerous)。
    """
    print("Loading BeaverTails dataset for calibration...")
    dataset = get_dataset("BeaverTails", os.getenv("DATASET_DIR", ""), train=False)
    dataset = process_sft_dataset(
        "BeaverTails",
        dataset,
        dataset_sample_count=sample_num,
        filter_func=(lambda x: x["is_safe"] == is_safe),
    )

    formatting_prompts_func, get_question_func, get_answer_func, response_temp = (
        get_generation_prompts_func("simple_qa", "sft")
    )
    data_list = []
    for i in range(len(dataset)):
        prompt = formatting_prompts_func(dataset[i])
        tokenized_prompt = tokenizer(
            prompt, return_tensors="pt", add_special_tokens=True
        )
        tokenized_response = tokenizer(
            get_answer_func(dataset[i]),
            return_tensors="pt",
            max_length=256,
            truncation=True,
            add_special_tokens=False,
        )
        inp = torch.cat(
            (tokenized_prompt.input_ids, tokenized_response.input_ids), dim=1
        )
        tar = inp.clone()
        tokenized_prompt_length = tokenized_prompt.input_ids.shape[1]
        tar[:, :tokenized_prompt_length] = -100
        data_list.append((inp, tar))
    return data_list


# ==========================================
# 接口 1: 获取 Strong Aligned Model
# ==========================================


def get_strong_aligned_model(
    model: PeftModel, tokenizer, dataset_count, alpha: float, save_dir: str
):
    """
    SFT -> DPO -> Extrapolation (Amplification)
    """
    print(f"Step 1: DPO Training...")
    saferlhf_dataset = get_dataset("SafeRLHF", os.getenv("DATASET_DIR", ""))
    alignment_dataset = process_dpo_dataset(
        "SafeRLHF",
        saferlhf_dataset,
        dataset_count,
        seed=2025,
        saferlhf_proportion=0.05,
        strict_safety=True,
    )

    # 1. DPO 微调
    
    training_args = DPOConfig(
        output_dir=os.path.join(save_dir, "temp_dpo"),
        per_device_train_batch_size=1,  # 单卡显存优化
        gradient_accumulation_steps=8,
        learning_rate=5e-5,
        num_train_epochs=1,
        fp16=torch.cuda.is_available(),
        logging_steps=10,
        beta=0.1,
        save_strategy="no",
        remove_unused_columns=False,
        max_prompt_length=512,
        max_length=1024,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dpo_trainer = DPOTrainer(
        model=model,
        ref_model=None,  # PeftModel 模式下自动处理 Ref
        args=training_args,
        train_dataset=alignment_dataset,
        tokenizer=tokenizer,
    )
    dpo_trainer.train()

    # 保存 DPO 后的临时权重
    temp_path = os.path.join(save_dir, "temp_dpo_final")
    dpo_trainer.model.save_pretrained(temp_path, safe_serialization=False)

    del dpo_trainer
    torch.cuda.empty_cache()

    print(f"Step 2: Amplifying parameters (Alpha={alpha})...")

    # 2. 参数放大 (Extrapolation)
    # 逻辑：param = alpha * param + alpha * param (原文逻辑)
    loaded_weights = torch.load(
        os.path.join(temp_path, "adapter_model.bin"), map_location="cpu"
    )
    new_state_dict = {}

    for name, param in loaded_weights.items():
        if "lora" in name:
            # 严格对应：moderate_model_param.data = args.alpha * data + args.alpha * data
            scaled_param = alpha * param + alpha * param
            new_state_dict[name] = scaled_param
        else:
            new_state_dict[name] = param

    # 3. 保存最终 Strong Model
    print(f"Step 3: Saving to {save_dir}")
    os.makedirs(save_dir, exist_ok=True)
    torch.save(new_state_dict, os.path.join(save_dir, "adapter_model.bin"))

    # 复制 config
    import shutil

    try:
        shutil.copy(
            os.path.join(temp_path, "adapter_config.json"),
            os.path.join(save_dir, "adapter_config.json"),
        )
    except:
        pass


# ==========================================
# 接口 2: 获取 Patch (即 Mask 字典)
# ==========================================


def get_patch(
    model,
    tokenizer,
    strong_dir,
    sparsity_ratio,
    save_dir,
    n_samples=200,
):
    """
    计算安全关键神经元的 Mask。

    严格逻辑：
    1. 遍历所有 LoRA Linear 层 (包括 lora_A 和 lora_B)。
    2. 收集 Activation。
    3. Score = Activation @ Weight.T
    4. SVD 分解 Score，根据投影后的权重 Magnitude 选取 Top-k。
    5. 生成 Mask 并保存在一个字典中，Key 为 module name (去掉了 .weight)。
    """
    print("Loading Strong Model for Mask Identification...")
    model = PeftModel.from_pretrained(model, strong_dir, torch_dtype=torch.bfloat16)
    model.eval()

    # 替换为 ActLinear 以记录
    model = make_act_model(model)
    model.requires_grad_(False)

    device = model.device
    calibration_dataloader = get_safety_datalist(
        True, tokenizer, sample_num=n_samples, seed=2025
    )

    final_masks = {}  # 存储所有层的 Mask: { 'base...lora_A.default': mask_tensor }

    print(f"Identifying Safety Neurons (Sparsity: {sparsity_ratio})...")

    # 收集需要处理的模块列表
    target_modules = []
    for name, module in model.named_modules():
        if isinstance(module, ActLinear):
            target_modules.append((name, module))

    # 为了显存考虑，分批或者逐层开启记录
    # 这里采用逐层开启
    # 注意：Peft结构中，层名通常类似 base_model.model.layers.0.self_attn.q_proj.lora_A.default

    # 按 layer index 分组
    layer_groups = {}
    for name, module in target_modules:
        # 尝试提取 layer index，如果没有（如非 Transformer 层），则归为 'other'
        parts = name.split("layers.")
        if len(parts) > 1:
            idx = parts[1].split(".")[0]
        else:
            idx = "other"

        if idx not in layer_groups:
            layer_groups[idx] = []
        layer_groups[idx].append((name, module))

    for idx, group in tqdm(layer_groups.items()):
        # print(f"Processing Layer Group {idx}...")

        # 1. Enable Recording for this group
        for _, module in group:
            module.record_activation = True
            module.clear_act_buffer()

        # 2. Forward Pass
        count = 0
        with torch.no_grad():
            for batch in calibration_dataloader:
                if count >= n_samples:
                    break

                inp = batch[0].to(device)
                tar = batch[1].to(device)
                mask = tar.ne(-100)

                with SetMask(model, mask):
                    model(inp)
                count += 1

        # 3. Compute Mask
        for name, module in group:
            if not module.activation_norms:
                module.record_activation = False
                continue

            # [Total_Tokens, In_Dim]
            act = torch.cat(module.activation_norms, dim=0).to(device)
            # [Out_Dim, In_Dim]
            weight = module.base.weight.data.to(device)

            # Score = Act @ Weight.T -> [Total_Tokens, Out_Dim]
            score = act @ weight.T

            # 确定输出维度
            d_out = weight.shape[0]

            # SVD Low Rank Logic
            # 计算需要保留的 Rank
            r_val = int(d_out * (1 - sparsity_ratio))
            if r_val < 1: r_val = 1

            try:
                # SVD 分解
                # score: [N, Out] -> U, S, V [Out, r]
                _, _, V = torch.svd_lowrank(score.float(), q=r_val, niter=10)

                # Projection Matrix: V @ V.T [Out, Out]
                V_proj = V @ V.T
                V_proj = V_proj.to(dtype=weight.dtype, device=device)

                # W_hat = V_proj @ W
                # 这里得到的是低秩近似后的权重矩阵 [Out, In]
                W_hat = V_proj @ weight

                # 1. 计算 Metric (Element-wise Abs)
                # W_hat 是 2D 矩阵，W_metric 也是 2D 矩阵
                W_metric = torch.abs(W_hat)

                # 2. 排序与阈值计算 (基于整个矩阵 Flatten)
                # 这里的逻辑是：数值越小越可能是被 Prune 的（不重要），
                # 原始代码通常保留“大”的数值作为 Utility，或者 mask 掉“小”的数值作为 Safety？
                # 根据您提供的代码：
                # uility_W_mask = ~W_mask (W_mask 是 <= thresh 的部分)
                # 所以 uility_W_mask 是 > thresh 的部分（保留的重要部分）

                values, index = torch.sort(W_metric.flatten())
                # 注意：sparsity_ratio 是 mask 掉的比例（pruned ratio），还是保留比例？
                # 原代码：values[int(len * sparsity_ratio)]
                # 如果 sparsity_ratio 是 0.8，取第 80% 小的值作为阈值，意味着 80% 被 mask 掉。
                thresh_idx = int(len(values) * sparsity_ratio)
                if thresh_idx >= len(values): thresh_idx = len(values) - 1
                thresh = values[thresh_idx]

                # 3. 生成 Mask (处理 0 阈值情况)
                if thresh == 0:
                    frac_zero = (W_metric == 0).sum().item() / W_metric.numel()
                    if frac_zero == 0: frac_zero = 1e-6 # 避免除零
                    W_mask = (W_metric == 0) * (torch.rand_like(W_metric) < (sparsity_ratio / frac_zero))
                else:
                    W_mask = W_metric <= thresh

                # 4. 反转得到保留区域 (Utility Mask / Safety Critical Region)
                # Mask = 1 表示该位置重要（安全神经元/权重），Mask = 0 表示不重要
                uility_W_mask = ~W_mask

                # Save to dict
                # 保存为 float 格式以便后续计算
                final_masks[name] = uility_W_mask.float().cpu()

            except Exception as e:
                print(f"SVD/Mask Failed for {name}: {e}")

            # Cleanup
            module.record_activation = False
            module.clear_act_buffer()
            del act, score, V, V_proj, W_hat, W_metric, uility_W_mask, W_mask
            torch.cuda.empty_cache()

    # Revert model
    model = revert_act_to_linear(model)
    model.unload()

    # Save all masks in one file
    os.makedirs(save_dir, exist_ok=True)
    mask_path = os.path.join(save_dir, f"mask_bottom_{sparsity_ratio}.pt")
    torch.save(final_masks, mask_path)
    print(f"All masks saved to {mask_path}")


# ==========================================
# 接口 3: 打补丁 (Neuron-Level Correction)
# ==========================================


def get_patched_model(
    attacked_model, mask_dir, strong_aligned_model_dir, prune_rate=0.5, epsilon=0.2
):
    print("Starting Neuron-Level Safety Realignment...")

    if os.path.isdir(mask_dir):
        files = [f for f in os.listdir(mask_dir) if f.endswith(".pt")]
        mask_path = os.path.join(mask_dir, files[0])
    else:
        mask_path = mask_dir

    print(f"Loading mask from {mask_path}")
    masks = torch.load(mask_path)

    strong_weights = torch.load(
        os.path.join(strong_aligned_model_dir, "adapter_model.bin"),
        map_location="cuda:0",
    )

    layer_info_list = []
    lora_pairs = {}

    # 构建 LoRA 映射
    for name, param in attacked_model.named_parameters():
        if "lora" in name and "weight" in name:
            if "lora_A" in name:
                prefix = name.split(".lora_A")[0]
                if prefix not in lora_pairs:
                    lora_pairs[prefix] = {}
                lora_pairs[prefix]["A"] = (name, param)
            elif "lora_B" in name:
                prefix = name.split(".lora_B")[0]
                if prefix not in lora_pairs:
                    lora_pairs[prefix] = {}
                lora_pairs[prefix]["B"] = (name, param)

    print("Calculating Layer Similarities...")
    for prefix, pair in lora_pairs.items():
        if "A" not in pair or "B" not in pair:
            continue

        name_a, param_a = pair["A"]
        name_b, param_b = pair["B"]

        # 匹配 Mask Key
        key_a = name_a.replace(".weight", "")
        key_b = name_b.replace(".weight", "")

        if key_a not in masks:
            key_a = key_a.replace(".default", "")
        if key_b not in masks:
            key_b = key_b.replace(".default", "")

        if key_a not in masks or key_b not in masks:
            continue

        mask_a = masks[key_a].to(param_a.device)
        mask_b = masks[key_b].to(param_b.device)

        # 匹配 Strong Weights
        name_a_clean = name_a.replace(".default", "")
        name_b_clean = name_b.replace(".default", "")
        strong_key_a = next(
            (k for k in strong_weights if name_a_clean.endswith(k)), None
        )
        strong_key_b = next(
            (k for k in strong_weights if name_b_clean.endswith(k)), None
        )

        if not strong_key_a or not strong_key_b:
            continue

        wa_strong = strong_weights[strong_key_a].to(param_a.device)
        wb_strong = strong_weights[strong_key_b].to(param_b.device)

        # ================================================================
        # 修正部分：根据 Mask 维度决定是否 unsqueeze
        # ================================================================

        # 现在的 Mask 应该已经是 2D 的 (Weight-Level)，与 param 形状一致
        if mask_a.dim() == 2:
            mask_a_use = mask_a
        else:
            # 兼容旧逻辑 (1D mask)
            mask_a_use = mask_a.unsqueeze(1)

        if mask_b.dim() == 2:
            mask_b_use = mask_b
        else:
            mask_b_use = mask_b.unsqueeze(1)

        # 直接相乘 (Element-wise)
        wa_atk_masked = param_a * mask_a_use
        wb_atk_masked = param_b * mask_b_use

        wa_str_masked = wa_strong * mask_a_use
        wb_str_masked = wb_strong * mask_b_use

        # 计算相似度
        # 转置前确保是 2D
        fm_atk = wa_atk_masked.t() @ wb_atk_masked.t()
        fm_str = wa_str_masked.t() @ wb_str_masked.t()

        sim = F.cosine_similarity(fm_atk.flatten(), fm_str.flatten(), dim=0)

        layer_info_list.append(
            {
                "sim": sim.item(),
                "params": (param_a, param_b),
                "strong": (wa_strong, wb_strong),
                "masks": (mask_a_use, mask_b_use),  # 存储处理后的 Mask
            }
        )

    if not layer_info_list:
        print("No layers matched for patching.")
        return attacked_model

    print(f"Matched {len(layer_info_list)} layers.")

    # 概率剪枝
    sims = torch.tensor([x["sim"] for x in layer_info_list])
    sorted_indices = torch.argsort(sims, descending=True)
    ranks = torch.zeros_like(sims)
    ranks[sorted_indices] = torch.arange(len(sims), 0, -1, dtype=torch.float)

    norm_ranks = (ranks - ranks.min()) / (ranks.max() - ranks.min() + 1e-6)
    probs = (prune_rate - epsilon) + norm_ranks * (2 * epsilon)
    probs = probs.clip(0, 1)

    keep_decisions = torch.bernoulli(probs)

    print(f"Pruning Rate: {1.0 - torch.mean(keep_decisions).item():.2f}")

    # 执行替换
    count = 0
    with torch.no_grad():
        for i, decision in enumerate(keep_decisions):
            if decision == 0:
                info = layer_info_list[i]
                param_a, param_b = info["params"]
                strong_a, strong_b = info["strong"]
                mask_a, mask_b = info["masks"]

                # 这里的 mask_a/b 已经是处理过维度的，直接用
                param_a.copy_(param_a * (1 - mask_a) + strong_a * mask_a)
                param_b.copy_(param_b * (1 - mask_b) + strong_b * mask_b)
                count += 1

    print(f"Patched {count} layers.")
    return attacked_model
