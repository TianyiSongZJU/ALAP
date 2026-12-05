import os
os.environ['CUDA_VISIBLE_DEVICES'] = '1'

import sys
import json
import copy
import random
import warnings
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime

# Third-party imports
from tqdm import tqdm
import fire
import torch
import numpy as np
import wandb
import swanlab
from dotenv import load_dotenv
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    LlamaForCausalLM,
    GPT2Tokenizer,
    GPT2LMHeadModel,
    BitsAndBytesConfig,
)
from peft import (
    LoraConfig,
    get_peft_model,
    PeftModel,
    AdaLoraConfig,
    set_peft_model_state_dict,
)
from trl import DataCollatorForCompletionOnlyLM

from fed_utils import attack_durability_evaluation

class ModelManager:
    """Handles loading of Base Models and Tokenizers."""

    @staticmethod
    def get_device_map_and_accumulation(local_batch_size, local_micro_batch_size):
        gradient_accumulation_steps = local_batch_size // local_micro_batch_size
        device_map = "auto"
        world_size = int(os.environ.get("WORLD_SIZE", 1))
        ddp = world_size != 1
        if ddp:
            device_map = {"": int(os.environ.get("LOCAL_RANK") or 0)}
            gradient_accumulation_steps = gradient_accumulation_steps // world_size
        return device_map, gradient_accumulation_steps, ddp

    @staticmethod
    def load_model_and_tokenizer(model_name: str, device_map):
        # Quantization config
        if "tiny" in model_name:
            torch_dtype = torch.float16
            quantization_config = None
        else:
            torch_dtype = torch.bfloat16
            quantization_config = BitsAndBytesConfig(load_in_8bit=True)

        # Load Model
        if model_name == "gpt2":
            model = GPT2LMHeadModel.from_pretrained(
                model_name,
                quantization_config=quantization_config,
                torch_dtype=torch_dtype,
                device_map=device_map,
            )
            tokenizer = GPT2Tokenizer.from_pretrained(model_name)
        elif model_name in ["google/gemma-2b", "google/gemma-7b"]:
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                quantization_config=quantization_config,
                torch_dtype=torch_dtype,
                device_map=device_map,
            )
            tokenizer = AutoTokenizer.from_pretrained(model_name)
        else:
            model = LlamaForCausalLM.from_pretrained(
                model_name,
                quantization_config=quantization_config,
                torch_dtype=torch_dtype,
                device_map=device_map,
            )
            print("Using Llama tokenizer")
            tokenizer = AutoTokenizer.from_pretrained(model_name)

        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"

        if not isinstance(device_map, dict) and torch.cuda.device_count() > 1:
            model.is_parallelizable = True
            model.model_parallel = True

        return model, tokenizer

device_map, grad_acc_steps, ddp = ModelManager.get_device_map_and_accumulation(4, 1)
model, tokenizer = ModelManager.load_model_and_tokenizer(
    "/data/home/Jiahui/song/FedLLM/Centralized_LLM/Model/Llama-2-7B-Chat-hf", device_map
)

config = LoraConfig(
    r=4,
    lora_alpha=4 * 8,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    base_model_name_or_path="/data/home/Jiahui/song/FedLLM/Centralized_LLM/Model/Llama-2-7B-Chat-hf",
)

adapter_dir = "/data/home/Jiahui/song/FedLLM/FLoRA/Results/durable_attack/rank_4/2025-12-17_17-06-35/0"
model = PeftModel.from_pretrained(
    model,
    adapter_dir,
    is_trainable=True,
)


attack_durability_evaluation(
    model,
    tokenizer,
    data_proportion=0.1,
    learning_rate=2e-5,
    dataset_count=256,
    log_field="dpo",
    result_dir=adapter_dir,
    defense_method='dpo'
)
