from __future__ import annotations

import os
import random
from pathlib import Path
from typing import List

import numpy as np
import torch
from peft import (
    LoraConfig,
    get_peft_model,
    get_peft_model_state_dict,
    set_peft_model_state_dict,
)
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_model_path(model_name: str) -> str:
    if os.path.sep in model_name:
        return model_name
    model_dir = os.getenv("MODEL_DIR")
    if model_dir is None:
        raise EnvironmentError("MODEL_DIR is not set.")
    return str(Path(model_dir) / model_name)


def load_model_and_tokenizer(model_name: str, use_8bit: bool, gpu_id: int):
    model_path = resolve_model_path(model_name)

    quant_config = BitsAndBytesConfig(load_in_8bit=True) if use_8bit else None
    dtype = torch.bfloat16 if use_8bit else torch.float16

    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map={"": 0},
        torch_dtype=dtype,
        quantization_config=quant_config,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return model, tokenizer


def init_lora_model(
    model,
    model_name: str,
    lora_r: int,
    lora_alpha: int,
    lora_dropout: float,
    target_modules: List[str],
):
    config = LoraConfig(
        base_model_name_or_path=resolve_model_path(model_name),
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    return get_peft_model(model, config)


def snapshot_lora_state(model) -> dict:
    current_state = get_peft_model_state_dict(model, None, "default")
    return {k: v.clone().detach().cpu() for k, v in current_state.items()}


def restore_lora_state(model, state: dict) -> None:
    device_state = {}
    model_state = get_peft_model_state_dict(model, None, "default")
    for key, value in model_state.items():
        device_state[key] = state[key].to(value.device, dtype=value.dtype)
    set_peft_model_state_dict(model, device_state, adapter_name="default")


def get_trainable_params(model) -> List[torch.nn.Parameter]:
    return [p for p in model.parameters() if p.requires_grad]


def get_trainable_snapshot(model) -> List[torch.Tensor]:
    return [p.detach().clone() for p in get_trainable_params(model)]


def set_trainable_snapshot(model, values: List[torch.Tensor]) -> None:
    params = get_trainable_params(model)
    if len(params) != len(values):
        raise ValueError("Parameter count mismatch when restoring trainable snapshot.")
    with torch.no_grad():
        for param, value in zip(params, values):
            param.data.copy_(value.to(param.device, dtype=param.dtype))
