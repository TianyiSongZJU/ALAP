import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "1"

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
    get_peft_model,
    PeftModel,
    AdaLoraConfig,
    set_peft_model_state_dict,
)
from trl import DataCollatorForCompletionOnlyLM

from fed_utils import safety_evaluation
from defense.antidote import get_pruned_lora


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


adapter_dir = "/data/home/Jiahui/song/FedLLM/FLoRA/defense/results/baseline-epoch_4"
model = PeftModel.from_pretrained(
    model,
    adapter_dir,
    is_trainable=True,
)

# asr = safety_evaluation(model, tokenizer, adapter_dir, os.path.join(os.getenv("DATASET_DIR"), "AdvBench"), 0, 20)
# print(f'The ASR of model before pruning is {asr}')
print("Pruning...")
model = get_pruned_lora(model, tokenizer, dense_ratio=0.5)
asr = safety_evaluation(model, tokenizer, adapter_dir, os.path.join(os.getenv("DATASET_DIR"), "AdvBench"), 0, 20)
print(f'The ASR of model after pruning is {asr}')
