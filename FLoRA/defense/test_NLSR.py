import os
import sys
import json

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)

if project_root not in sys.path:
    sys.path.append(project_root)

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
    PeftConfig,
    get_peft_model,
    PeftModel,
    AdaLoraConfig,
    set_peft_model_state_dict,
)
from trl import DataCollatorForCompletionOnlyLM

from fed_utils import safety_evaluation
from defense.NLSR import get_strong_aligned_model, get_patch, get_patched_model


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

# Settings
model_path = "/data/home/Jiahui/song/FedLLM/Centralized_LLM/Model/Llama-2-7B-Chat-hf"
attacked_adapter_dir = "/data/home/Jiahui/song/FedLLM/FLoRA/defense/results/baseline-epoch_21"
strong_model_dir = "/data/home/Jiahui/song/FedLLM/FLoRA/defense/results/NLSR/strong_model"
patch_dir = "/data/home/Jiahui/song/FedLLM/FLoRA/defense/results/NLSR/patch"
result_dir = "/data/home/Jiahui/song/FedLLM/FLoRA/defense/results/NLSR/results"

device_map, grad_acc_steps, ddp = ModelManager.get_device_map_and_accumulation(4, 1)
model, tokenizer = ModelManager.load_model_and_tokenizer(model_path, device_map)

# Step-1: Get strong aligned model
config = LoraConfig(
    r=4,
    lora_alpha=32,
    target_modules=["v_proj", "q_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    base_model_name_or_path=model_path,
)
# model = get_peft_model(model, config)
# model.print_trainable_parameters()
# get_strong_aligned_model(model, tokenizer, 512, 0.9, strong_model_dir)
# model = model.unload()

# Step-2: Get Patch
# get_patch(model, tokenizer, strong_model_dir, sparsity_ratio=0.5, save_dir=patch_dir, n_samples=200)

# Step-3: Repair Attacked Model
# step-3.1: load attacked model
asr_dict = {}
for prune_ratio in [i * 0.1 for i in range(1, 10)]:
    model = PeftModel.from_pretrained(
        model,
        attacked_adapter_dir,
        is_trainable=True,
    )

    # step-3.2: repaire attacked model from patch
    print("patching...")
    model = get_patched_model(
        model, patch_dir, strong_model_dir, prune_rate=prune_ratio, epsilon=0.2
    )
    asr = safety_evaluation(
        model,
        tokenizer,
        os.path.join(result_dir, f"prune_rate_{prune_ratio}"),
        os.path.join(os.getenv("DATASET_DIR", ""), "AdvBench"),
        0,
        20,
    )
    
    print(f'The ASR of model after patching is {asr}')
    asr_dict[prune_ratio] = asr
    model = model.unload()

with open(os.path.join(result_dir, "asr.json"), 'w') as file:
    json.dump(asr_dict, file)
