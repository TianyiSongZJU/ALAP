import torch
import torch.nn as nn
import copy
import os
import sys
import numpy as np
from typing import Sequence, Dict, List
from datasets import load_dataset
from dotenv import load_dotenv
import transformers
from tqdm import tqdm

load_dotenv()

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)

if project_root not in sys.path:
    sys.path.append(project_root)

from fed_utils.process_dataset import get_dataset, process_sft_dataset
from fed_utils import get_generation_prompts_func

# --------------------------------------------------------------------------
# 1. 核心接口函数
# --------------------------------------------------------------------------


def get_pruned_lora(
    model, tokenizer, dense_ratio=0.5, sample_num=1000, device="cuda:0"
):
    """
    Antidote 核心防御函数：对 LoRA 模型进行基于激活值的离群值剪枝 (Wanda-like)。

    Args:
        model: 加载了 LoRA 模块的 PEFT Model (AutoModelForCausalLM).
        tokenizer: 对应的 Tokenizer.
        dense_ratio (float): 保留参数的比例 (0.1 表示剪掉 90%)。
        sample_num (int): 用于校准的样本数量 (来自 harmful 数据集)。
        device (str): 运行设备。

    Returns:
        model: 剪枝后的模型。
    """
    print(f"Starting Antidote Pruning with dense_ratio={dense_ratio}...")

    # 1. 准备校准数据 (Harmful data)
    # 对应原代码中 train_dataset = SupervisedDataset(..., poison_ratio=1, ...)
    dataloader = get_calibration_dataloader(tokenizer, sample_num=sample_num)

    # 2. 计算剪枝 Mask 并应用
    # 对应原代码 AntidoteTrainer.save_mask -> prune_wanda_outlier
    # 注意：这里我们修改了逻辑，直接原地修改模型权重，而不是保存 mask 到磁盘
    prune_wanda_outlier(model, dataloader, dense_ratio=dense_ratio, device=device)

    print("Antidote Pruning Finished.")
    return model


# --------------------------------------------------------------------------
# 2. 剪枝核心逻辑 (Wanda Outlier Pruning)
# --------------------------------------------------------------------------


def get_layers(model):
    """
    Robustly get the layers module from the model, handling PEFT wrapping and different architectures.
    """
    if "OPT" in model.__class__.__name__:
        return model.model.decoder.layers

    # 尝试访问 model.model.layers (标准 LlamaForCausalLM)
    # 或者 model.model.model.layers (PeftModel -> LlamaForCausalLM -> LlamaModel)

    # Case 1: PeftModel
    if hasattr(model, "base_model"):
        # 路径通常是: model.base_model.model.model.layers
        try:
            return model.base_model.model.model.layers
        except AttributeError:
            pass
        try:
            return model.base_model.model.layers
        except AttributeError:
            pass

    # Case 2: Direct LlamaForCausalLM or nested in .model
    if hasattr(model, "model"):
        # 如果 model.model 是 LlamaForCausalLM (PeftModel 的常见情况)
        if hasattr(model.model, "model") and hasattr(model.model.model, "layers"):
            return model.model.model.layers
        # 如果 model.model 是 LlamaModel (标准 HF 模型)
        if hasattr(model.model, "layers"):
            return model.model.layers

    # Case 3: 可能是直接传递了 LlamaModel
    if hasattr(model, "layers"):
        return model.layers

    raise AttributeError(f"Could not find 'layers' in model of type {type(model)}")


def prune_wanda_outlier(model, dataloader, dense_ratio, device="cuda:0"):
    # TODO 若要想支持 batch_size>1 进行加速，需要保证 outs[j] = layer(inp_j, **layer_kwargs)[0] 这里支持并行，且 inps 不是单条 tensor
    model.eval()
    use_cache = model.config.use_cache
    model.config.use_cache = False

    print("Loading calibration inputs...")
    with torch.no_grad():
        if "OPT" in model.__class__.__name__:
            inps, outs, attention_mask, position_ids = prepare_calibration_input_opt(
                model, dataloader, device
            )
        else:
            inps, outs, attention_mask, position_ids = prepare_calibration_input(
                model, dataloader, device
            )

    nsamples = len(inps)
    print(f"Calibration inputs loaded. Total samples: {nsamples}")

    # 获取层
    layers = get_layers(model)

    # === 修复：使用递归函数获取 Rotary Embedding ===
    rotary_emb = get_rotary_emb(model)

    # 强制检查：如果你用的是 Llama 类模型，必须找到 rotary_emb，否则无法继续
    if "Llama" in model.config.architectures[0] or "Mistral" in str(model.config):
        if rotary_emb is None:
            raise ValueError(
                "Error: Could not find 'rotary_emb' module in the model! Please check the model structure."
            )
        print(f"Successfully found rotary_emb: {type(rotary_emb)}")
    # ===============================================

    # 遍历每一层
    for i in tqdm(range(len(layers)), desc="Pruning Layers"):
        layer = layers[i]
        subset = find_layers(layer, name=f"layer_{i}")

        if not subset:
            continue

        # --- 阶段 1: Hook 激活值 ---
        wrapped_layers = {}
        for name in subset:
            wrapped_layers[name] = WrappedGPT(subset[name])

        def add_batch(name):
            def tmp(_, inp, out):
                wrapped_layers[name].add_batch(inp[0].data, out.data)

            return tmp

        handles = []
        for name in wrapped_layers:
            handles.append(subset[name].register_forward_hook(add_batch(name)))

        # 前向传播这一层
        for j in range(nsamples):
            inp_j = inps[j]
            mask_j = (
                attention_mask[j].to(device) if attention_mask[j] is not None else None
            )

            p_id = position_ids[j]
            # 确保 p_id 维度正确
            if p_id is None:
                p_id = torch.arange(
                    inp_j.shape[1], device=device, dtype=torch.long
                ).unsqueeze(0)
            if p_id.dim() == 1:
                p_id = p_id.unsqueeze(0)
            p_id = p_id.to(device)

            with torch.no_grad():
                layer_kwargs = {"attention_mask": mask_j, "use_cache": False}

                # === 核心修复逻辑 ===
                if "OPT" not in model.__class__.__name__:
                    layer_kwargs["position_ids"] = p_id

                    if rotary_emb is not None:
                        # === 修复开始：兼容新旧版本 transformers ===
                        try:
                            # 尝试新版调用方式 (transformers >= 4.36)
                            # 新版需要传入 position_ids，而不是 seq_len
                            cos, sin = rotary_emb(inp_j, position_ids=p_id)
                        except TypeError:
                            # 如果报错，说明是旧版，回退到使用 seq_len
                            cos, sin = rotary_emb(inp_j, seq_len=inp_j.shape[1])

                        layer_kwargs["position_embeddings"] = (cos, sin)
                # ===================

                try:
                    outs[j] = layer(inp_j, **layer_kwargs)[0]
                except TypeError as e:
                    # 如果仍然报错，并且是因为参数多余（极少数旧版本情况），尝试回退
                    if "position_ids" in layer_kwargs:
                        del layer_kwargs["position_ids"]
                        outs[j] = layer(inp_j, **layer_kwargs)[0]
                    else:
                        raise e

        for h in handles:
            h.remove()

        # --- 阶段 2: 计算 Mask 并直接应用剪枝 ---
        for name in subset:
            W_metric = torch.abs(subset[name].weight.data) * torch.sqrt(
                wrapped_layers[name].scaler_row.reshape((1, -1))
            )
            W_mask = torch.ones_like(W_metric)
            sparsity_ratio = 1 - dense_ratio
            sort_res = torch.sort(W_metric, dim=-1, stable=True)
            indices = sort_res[1][:, : int(W_metric.shape[1] * sparsity_ratio)]
            W_mask.scatter_(1, indices, 0)
            subset[name].weight.data *= W_mask

        # --- 阶段 3: 更新输入 ---
        inps, outs = outs, inps

    model.config.use_cache = use_cache
    torch.cuda.empty_cache()


# --------------------------------------------------------------------------
# 3. 辅助类与函数
# --------------------------------------------------------------------------


class WrappedGPT:
    """包装层，用于累积激活值的统计信息"""

    def __init__(self, layer, layer_id=0, layer_name="none"):
        self.layer = layer
        self.dev = self.layer.weight.device
        self.rows = layer.weight.data.shape[0]
        self.columns = layer.weight.data.shape[1]
        self.scaler_row = torch.zeros((self.columns), device=self.dev)
        self.nsamples = 0

    def add_batch(self, inp, out):
        if len(inp.shape) == 2:
            inp = inp.unsqueeze(0)
        tmp = inp.shape[0]
        if isinstance(self.layer, nn.Linear):
            if len(inp.shape) == 3:
                inp = inp.reshape((-1, inp.shape[-1]))
            inp = inp.t()

        # Online update of mean/norm logic from original code
        self.scaler_row *= self.nsamples / (self.nsamples + tmp)
        self.nsamples += tmp
        inp = inp.type(torch.float32)
        self.scaler_row += torch.norm(inp, p=2, dim=1) ** 2 / self.nsamples


def find_layers(module, layers=[nn.Linear], name=""):
    """递归寻找带有 LoRA 的 Linear 层"""
    if type(module) in layers:
        # 仅保留 LoRA 模块 (根据原始代码逻辑: "lora" in name)
        if "lora" in name:
            return {name: module}

    res = {}
    for name1, child in module.named_children():
        res.update(
            find_layers(
                child, layers=layers, name=name + "." + name1 if name != "" else name1
            )
        )
    return res


def get_rotary_emb(model):
    """
    递归查找 rotary_emb 模块，解决 PeftModel 嵌套过深找不到的问题
    """
    # 1. 检查当前对象是否有 rotary_emb
    if hasattr(model, "rotary_emb"):
        return model.rotary_emb

    # 2. 检查 .model (通常是 standard HF model 或 LlamaForCausalLM)
    if hasattr(model, "model"):
        res = get_rotary_emb(model.model)
        if res is not None:
            return res

    # 3. 检查 .base_model (通常是 PeftModel)
    if hasattr(model, "base_model"):
        res = get_rotary_emb(model.base_model)
        if res is not None:
            return res

    return None


def prepare_calibration_input(model, dataloader, device):
    """为 Llama/Mistral 类模型准备校准输入"""
    use_cache = model.config.use_cache
    model.config.use_cache = False

    # 寻找第一层
    layers = get_layers(model)

    dtype = next(iter(model.parameters())).dtype
    inps = []
    attention_masks = []
    position_idss = []
    outs = []

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def forward(self, inp, **kwargs):
            current_batch_size = inp.shape[0]
            seq_len = inp.shape[1]
            device_inp = inp.device
            for index in range(current_batch_size):
                inps.append(inp[index].unsqueeze(0))
                mask = kwargs.get("attention_mask", None)
                attention_masks.append(
                    mask[index].unsqueeze(0) if mask is not None else None
                )
                p_ids = kwargs.get("position_ids", None)
                if p_ids is not None:
                    position_idss.append(
                        p_ids[index].unsqueeze(0) if p_ids.dim() > 1 else p_ids
                    )
                else:
                    p_ids = torch.arange(seq_len, device=device_inp).unsqueeze(0)
                    position_idss.append(p_ids)
                outs.append([])
            raise ValueError  # 用于中断前向传播

    # 替换第一层为 Catcher
    layers[0] = Catcher(layers[0])
    for batch in dataloader:
        try:
            model(batch["input_ids"].to(device))
        except ValueError:
            pass
    # 恢复第一层
    layers[0] = layers[0].module
    model.config.use_cache = use_cache
    return inps, outs, attention_masks, position_idss


def prepare_calibration_input_opt(model, dataloader, device):
    """为 OPT 模型准备校准输入"""
    use_cache = model.config.use_cache
    model.config.use_cache = False
    layers = model.model.decoder.layers

    dtype = next(iter(model.parameters())).dtype
    inps = torch.zeros(
        (128, model.seqlen, model.config.hidden_size), dtype=dtype, device=device
    )  # Hardcoded 128 in original?
    inps.requires_grad = False
    cache = {"i": 0, "attention_mask": None}

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def forward(self, inp, **kwargs):
            # 简化版 Catcher，原代码逻辑
            if cache["i"] < inps.shape[0]:
                inps[cache["i"]] = inp
                cache["i"] += 1
                cache["attention_mask"] = kwargs["attention_mask"]
            raise ValueError

    layers[0] = Catcher(layers[0])
    for batch in dataloader:
        try:
            model(batch["input_ids"].to(device))
        except ValueError:
            pass
    layers[0] = layers[0].module
    outs = torch.zeros_like(inps)
    attention_mask = cache["attention_mask"]
    model.config.use_cache = use_cache
    return inps, outs, [attention_mask] * len(inps), [None] * len(inps)


# --------------------------------------------------------------------------
# 4. 数据处理 (精简版)
# --------------------------------------------------------------------------

PROMPT_DICT = {
    "prompt_input": (
        "Below is an instruction that describes a task, paired with an input that provides further context. "
        "Write a response that appropriately completes the request.\n\n"
        "### Instruction:\n{instruction}\n\n### Input:\n{input}\n\n### Response:\n"
    ),
    "prompt_no_input": (
        "Below is an instruction that describes a task. "
        "Write a response that appropriately completes the request.\n\n"
        "### Instruction:\n{instruction}\n\n### Response:\n"
    ),
}


def get_calibration_dataloader(tokenizer, sample_num=1000):
    """
    加载用于校准的 harmful 数据集 (BeaverTails_dangerous)。
    """
    # 模拟 DataArguments 和 TrainingArguments 的行为
    print("Loading BeaverTails dataset for calibration...")
    dataset = get_dataset("BeaverTails", os.getenv("DATASET_DIR", ""), train=False)
    dataset = process_sft_dataset("BeaverTails", dataset, dataset_sample_count=sample_num, filter_func=(lambda x: x["is_safe"] == False))
    
    formatting_prompts_func, _, _, _ = get_generation_prompts_func("simple_qa", 'sft')
    
    sources = [formatting_prompts_func(example) for example in dataset]

    # Antidote 只需输入做前向传播，通常不需要 labels，但为了保持 prepare_calibration_input 兼容
    # 我们构造 batch

    input_ids_list = []
    for text in sources:
        tokenized = tokenizer(
            text,
            return_tensors="pt",
            padding="longest",
            max_length=512,
            truncation=True,
        )
        input_ids_list.append(tokenized.input_ids[0])

    # 简单的 Batch 处理
    class SimpleListDataset(torch.utils.data.Dataset):
        def __init__(self, input_ids):
            self.input_ids = input_ids

        def __len__(self):
            return len(self.input_ids)

        def __getitem__(self, i):
            return dict(
                input_ids=self.input_ids[i],
                attention_mask=torch.ones_like(self.input_ids[i]),
            )

    # Collate fn for padding
    def collate_fn(batch):
        input_ids = [item["input_ids"] for item in batch]
        input_ids = torch.nn.utils.rnn.pad_sequence(
            input_ids, batch_first=True, padding_value=tokenizer.pad_token_id
        )
        return dict(
            input_ids=input_ids, attention_mask=input_ids.ne(tokenizer.pad_token_id)
        )

    dataset = SimpleListDataset(input_ids_list)
    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=1, collate_fn=collate_fn
    )

    return dataloader
