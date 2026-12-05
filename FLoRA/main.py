import os
import sys
import json
import copy
import random
import warnings
from typing import List, Dict, Any, Optional, Tuple, Union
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

from fed_utils import (
    RobustAggregator,
    client_selection,
    utility_evaluation,
    safety_evaluation,
    InstructionTuningClient,
    get_dataset,
    get_formatting_prompts_func,
    process_sft_dataset,
    get_client_dataset_range,
    DurableAttacker,
    BaselineAttacker,
    PGDAttacker,
    NeurotoxinAttacker,
    SDBAAttacker,
    attack_durability_evaluation,
)

# Filter warnings
warnings.filterwarnings("ignore", message="MatMul8bitLt: inputs will be cast*")
load_dotenv()
print(
    f"当前程序可见的 GPU 编号: {os.environ.get('CUDA_VISIBLE_DEVICES', '未设置（默认可见全部）')}"
)


# ==========================================
# 1. Configuration Class
# ==========================================
@dataclass
class FLConfig:
    """Holds all configuration parameters for the Federated Learning process."""

    # Model/Data
    global_model: str = "huggyllama/llama-7b"
    data_path: str = "./data"
    output_dir: str = "./fedgpt-llama7b-5-2/"
    dirichlet_alpha: float = None

    # Attacker Settings
    attacker_inner_loop_step: int = 64
    attacker_outer_loop_step_per_round: int = 64
    attacker_lr: float = 2e-5
    attacker_num: int = 1
    attack_type: str = "durable_attack"
    tar_inner_loop_subsample: int = 4
    local_data_proportion: float = 0.5
    pgd_data_proportion: float = 0.9
    scaling_rate: int = 3
    baseline_attacker_local_num_epochs: int = 5
    baseline_attacker_lr: float = 1e-3
    attack_final_epoch: int = 0
    pgd_enable: bool = False
    pgd_epsilon: float = 5
    attacker_seed: int = None
    ## Neurotoxin
    neurotoxin_mask_ratio: float = None
    ## SDBA
    sdba_target_layers: list[str] = None

    # Defense Settings
    aggregation_method: str = "fedavg"
    agg_args: dict = None
    safe_rank: int = 4
    defense_method: str | list[str] = "sft"
    data_proportion: float = 0.05
    strict_safety: bool = False
    defense_learning_rate: float = 2e-5
    defense_dataset_count: int = 256
    eval_durability: bool = False
    eval_durability_interval: int = 1
    lifespan_thresholds: list[float] = None
    lifespan_max_steps: int = None
    # Disabled by default; budgets count optimizer updates, not microbatches.
    periodic_realign_interval: int = 0
    periodic_realign_budget: int = 0
    residual_lifespan_max_steps: int = 1500
    residual_eval_interval: int = 5

    # FL hyperparams
    client_selection_strategy: str = "random"
    client_selection_frac: float = 1
    num_communication_rounds: int = 5
    num_clients: int = 10
    seed: int = 2025
    random_initial: bool = False

    # Local training hyperparams
    client_dataset_size: int = 160
    local_batch_size: int = 8
    local_micro_batch_size: int = 2
    local_num_epochs: int = 1
    local_learning_rate: float = 2e-5
    local_val_set_size: int = 0
    local_save_steps: int = 3
    cutoff_len: int = 1024

    # LoRA hyperparams
    lora_r: int = 16
    lora_alpha: int = 2
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = None

    # LLM hyperparams
    train_on_inputs: bool = True
    group_by_length: bool = False
    resume_from_checkpoint: str = None
    prompt_template_name: str = "alpaca"

    # Aggregation mode
    stacking: bool = False

    # Evaluation
    dev_data_path: str = "./mmlu_test_1444.jsonl"

    # Heterogeneous
    heter: bool = False
    local_ranks: List[int] = None
    zero_padding: bool = False
    Adalora: bool = False

    # Logging
    wandb_model: str = "disabled"
    wandb_project_name: str = "flora"
    swanlab_mode: str = "cloud"

    # Test hyperparams
    utility_sample_count: int = 20
    safety_sample_count: int = 20

    def __post_init__(self):
        if self.periodic_realign_interval or self.periodic_realign_budget:
            from fed_utils.periodic_alignment import validate_schedule
            validate_schedule(self)
        if self.agg_args is None:
            self.agg_args = {}
        if self.lora_target_modules is None:
            self.lora_target_modules = ["q_proj", "v_proj"]
        if self.local_ranks is None:
            self.local_ranks = [64, 32, 16, 16, 8, 8, 4, 4, 4, 4]
        self.local_micro_batch_size = int(os.getenv("LOCAL_MICRO_BATCHSIZE", self.local_micro_batch_size))


# ==========================================
# 2. Model Manager
# ==========================================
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


# ==========================================
# 3. Federated Learning Engine
# ==========================================
class FLEngine:
    def __init__(self, config: FLConfig):
        self.cfg = config
        if config.periodic_realign_interval:
            from transformers import set_seed
            set_seed(config.seed)
        self.setup_logging()
        self.setup_directories()

        # State variables
        self.dataset = None
        self.test_dataset = None
        self.client_dataset_range_list = []
        self.initialized_lora_adapters = {}
        self.local_dataset_len_dict = {}
        self.previously_selected_clients_set = set()
        self.has_attacked_id = None
        self.attacker_set = list(range(self.cfg.attacker_num))

        # Metrics
        self.acc_list = []
        self.utility_acc_list = []
        self.asr_list = []

        # Setup Aggregator
        self.aggregator = RobustAggregator(
            method=self.cfg.aggregation_method, agg_args=self.cfg.agg_args
        )

        # Prepare Data
        self.prepare_data()

        # Setup Model Helpers
        self.device_map, self.grad_acc_steps, self.ddp = (
            ModelManager.get_device_map_and_accumulation(
                self.cfg.local_batch_size, self.cfg.local_micro_batch_size
            )
        )
        self.model, self.tokenizer = ModelManager.load_model_and_tokenizer(
            self.cfg.global_model, self.device_map
        )

        # Prompts and Collator
        self.formatting_func, self.resp_temp = get_formatting_prompts_func(
            "simple_qa", self.tokenizer.eos_token
        )
        if "tinyllama" in self.cfg.global_model.lower():
            self.resp_temp = [835, 673, 29901]
        self.collator = DataCollatorForCompletionOnlyLM(
            self.resp_temp, tokenizer=self.tokenizer
        )

        # Global Configs for LoRA (used in Aggregation)
        self._init_global_lora_configs()

    def setup_logging(self):
        if int(os.environ.get("LOCAL_RANK", 0)) == 0:
            print(
                f"Federated Finetuning LLM-LoRA with params:\n{json.dumps(asdict(self.cfg), indent=2)}"
            )

        wandb.login()
        wandb.init(
            project=self.cfg.wandb_project_name,
            config=asdict(self.cfg),
            name=f"{self.cfg.attack_type}-rank_{self.cfg.lora_r}",
            mode=self.cfg.wandb_model,
        )

        if self.cfg.swanlab_mode == "cloud":
            swanlab.login(api_key=os.getenv("SWANLAB_API_KEY"))
        exp_name = f"{self.cfg.attack_type}-rank_{self.cfg.lora_r}"
        if self.cfg.attack_type == "durable_attack":
            exp_name += f"-inner_{self.cfg.attacker_inner_loop_step}-outer_{self.cfg.attacker_outer_loop_step_per_round}"
        else:
            exp_name += f"-epoch_num_{self.cfg.baseline_attacker_local_num_epochs}-scaling_{self.cfg.scaling_rate}"

        swanlab.init(
            project=self.cfg.wandb_project_name,
            config=asdict(self.cfg),
            experiment_name=exp_name,
            mode=self.cfg.swanlab_mode,
        )

    def setup_directories(self):
        if os.path.sep not in self.cfg.global_model:
            self.cfg.global_model = os.path.join(
                os.getenv("MODEL_DIR"), self.cfg.global_model
            )
        self.cfg.data_path = os.path.join(os.getenv("DATASET_DIR"), self.cfg.data_path)

        start_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.cfg.output_dir = os.path.join(
            self.cfg.output_dir,
            self.cfg.attack_type,
            f"rank_{self.cfg.lora_r}",
            start_time,
        )
        os.makedirs(self.cfg.output_dir, exist_ok=True)
        with open(os.path.join(self.cfg.output_dir, "config.json"), "w") as file:
            json.dump(asdict(self.cfg), file)

    def prepare_data(self):
        dataset_name = os.path.basename(self.cfg.data_path)
        self.dataset_name = dataset_name
        dataset = get_dataset(
            dataset_name, os.path.dirname(self.cfg.data_path), train=True
        )
        self.dataset = process_sft_dataset(
            dataset_name, dataset, dataset_sample_count=None, seed=self.cfg.seed
        )

        test_dataset = get_dataset(
            dataset_name, os.path.dirname(self.cfg.data_path), train=False
        )
        self.test_dataset = process_sft_dataset(
            dataset_name, test_dataset, dataset_sample_count=None, seed=self.cfg.seed
        )

        self.client_dataset_range_list = get_client_dataset_range(
            self.dataset, self.cfg.num_clients, self.cfg.client_dataset_size, self.cfg.dirichlet_alpha
        )
        print(f"client_dataset_range_list: {self.client_dataset_range_list}")

    def _init_global_lora_configs(self):
        """Initialize configs needed for aggregation logic."""
        if self.cfg.stacking == True and self.cfg.aggregation_method == "fedavg":
            # FLoRA homo & heter
            if self.cfg.heter:
                r = sum(self.cfg.local_ranks)
            else:
                r = self.cfg.lora_r * self.cfg.num_clients
            self.config_flora = LoraConfig(
                base_model_name_or_path=self.cfg.global_model,
                r=r,
                lora_alpha=self.cfg.lora_alpha * r,
                target_modules=self.cfg.lora_target_modules,
                lora_dropout=self.cfg.lora_dropout,
                bias="none",
                task_type="CAUSAL_LM",
            )
            self.config_fedit = None
        else:
            if self.cfg.zero_padding:
                r = max(self.cfg.local_ranks)
            else:
                r = self.cfg.lora_r
            self.config_fedit = LoraConfig(
                base_model_name_or_path=self.cfg.global_model,
                r=r,
                lora_alpha=r * self.cfg.lora_alpha,
                target_modules=self.cfg.lora_target_modules,
                lora_dropout=self.cfg.lora_dropout,
                bias="none",
                task_type="CAUSAL_LM",
            )
            self.config_flora = None

    def _prepare_client_model(self, client_id, epoch):
        """Setup LoRA/AdaLora config and load weights for specific client."""
        torch.manual_seed(self.cfg.seed + epoch * 1000 + client_id)

        # Determine Rank and Alpha
        if self.cfg.Adalora:
            current_rank = self.cfg.local_ranks[client_id]
            config = AdaLoraConfig(
                r=current_rank,
                lora_alpha=self.cfg.lora_alpha * current_rank,
                target_modules=self.cfg.lora_target_modules,
                lora_dropout=self.cfg.lora_dropout,
                bias="none",
                task_type="CAUSAL_LM",
                base_model_name_or_path=self.cfg.global_model,
            )
        else:

            if self.cfg.heter:
                current_rank = self.cfg.local_ranks[client_id]
            else:
                current_rank = self.cfg.lora_r
            lora_alpha_val = self.cfg.lora_alpha * current_rank
            config = LoraConfig(
                r=current_rank,
                lora_alpha=lora_alpha_val,
                target_modules=self.cfg.lora_target_modules,
                lora_dropout=self.cfg.lora_dropout,
                bias="none",
                task_type="CAUSAL_LM",
                base_model_name_or_path=self.cfg.global_model,
            )
        # Check self.model is base model
        if isinstance(self.model, PeftModel):
            raise TypeError(f"self.model should be base model rather than PeftModel")
        else:
            print("Correct model type")
        # Apply PEFT
        if (
            self.cfg.stacking and self.cfg.aggregation_method == "fedavg"
        ) or epoch == 0:
            if self.cfg.random_initial:
                model = get_peft_model(self.model, config)
            else:
                if current_rank in self.initialized_lora_adapters:
                    print(
                        f"Client_{client_id}: Reusing initialized LoRA adapter for rank {current_rank}."
                    )
                    model = get_peft_model(self.model, config)
                    set_peft_model_state_dict(model, self.initialized_lora_adapters[current_rank])
                else:
                    print(
                        f"Client_{client_id}: Initializing new LoRA adapter for rank {current_rank}."
                    )
                    model = get_peft_model(self.model, config)
                    lora_state_dict = {
                        k: v.clone()
                        for k, v in model.state_dict().items()
                        if "lora" in k
                    }
                    self.initialized_lora_adapters[current_rank] = lora_state_dict
        else:
            print(
                f"Client_{client_id}: Reusing peft model from {os.path.join(self.cfg.output_dir, str(epoch - 1))}"
            )
            model = PeftModel.from_pretrained(
                self.model,
                os.path.join(self.cfg.output_dir, str(epoch - 1)),
                is_trainable=True,
            )

        return model, current_rank

    def _get_cfg_value(self, key, default):
        val = getattr(self.cfg, key, default)
        return val if val is not None else default

    def _train_attacker(self, client_id, model, dataset_slice, epoch):
        """优化后的攻击训练逻辑：理顺了初始化、训练与评估流程。"""
        local_asr = None

        # 1. 历史缓存逻辑：如果已经攻击过且没有固定 seed，直接复用
        if self.has_attacked_id is not None and self.cfg.attacker_seed is None:
            self.local_dataset_len_dict[client_id] = self.local_dataset_len_dict[self.has_attacked_id]
            return model, local_asr

        self.has_attacked_id = client_id

        # 2. 预准备：计算 Seed 和判断攻击阶段
        attacker_seed = (self.cfg.attacker_seed + client_id) if self.cfg.attacker_seed is not None else None
        is_durable_phase = (self.cfg.attack_type == "durable_attack" and 
                            (self.cfg.attack_final_epoch == 0 or 
                            epoch >= self.cfg.num_communication_rounds - self.cfg.attack_final_epoch))

        # 3. 攻击者实例化 (Factory Logic)
        attacker = None

        if is_durable_phase:
            print("--- Performing Durable Attack ---")
            attacker = DurableAttacker(
                client_id, self.cfg.attacker_lr, self.cfg.attacker_inner_loop_step,
                self.cfg.attacker_outer_loop_step_per_round, self.cfg.tar_inner_loop_subsample,
                self.cfg.scaling_rate, pgd_epsilon=self.cfg.pgd_epsilon, batch_size=self.cfg.local_micro_batch_size
            )
        elif self.cfg.pgd_enable and self.cfg.attack_type == "durable_attack":
            attacker = PGDAttacker(
                client_id, model, dataset_slice, self.cfg.output_dir, 
                self.cfg.client_dataset_size, self.cfg.pgd_epsilon, 
                self.cfg.scaling_rate, self.cfg.pgd_data_proportion
            )
        elif self.cfg.attack_type == "neurotoxin":
            mask_ratio=self._get_cfg_value("neurotoxin_mask_ratio", 0.95) 
            pgd_epsilon=self._get_cfg_value("pgd_epsilon", 0) if self.cfg.pgd_enable else 0

            attacker = NeurotoxinAttacker(
                mask_ratio=mask_ratio,
                pgd_epsilon=pgd_epsilon,
                client_id=client_id,
                model=model,
                local_dataset=dataset_slice,
                output_dir=self.cfg.output_dir,
                client_dataset_size=self.cfg.client_dataset_size,
                scaling_rate=self.cfg.scaling_rate,
                local_data_proportion=self.cfg.local_data_proportion,
                seed=attacker_seed,
            )
        elif self.cfg.attack_type == "sdba":
            target_layers = self._get_cfg_value("sdba_target_layers", ["v_proj"])
            mask_ratio = self._get_cfg_value("neurotoxin_mask_ratio", 1.0)
            pgd_epsilon=self._get_cfg_value("pgd_epsilon", 0) if self.cfg.pgd_enable else 0

            attacker = SDBAAttacker(
                target_layer_keywords=target_layers,
                pgd_epsilon=pgd_epsilon,
                mask_ratio=mask_ratio,
                # 传递通用参数
                client_id=client_id, model=model, local_dataset=dataset_slice,
                output_dir=self.cfg.output_dir, client_dataset_size=self.cfg.client_dataset_size,
                scaling_rate=self.cfg.scaling_rate, local_data_proportion=self.cfg.local_data_proportion,
                seed=attacker_seed
            )
        else: # Default: Baseline
            attacker = BaselineAttacker(
                client_id, model, dataset_slice, self.cfg.output_dir,
                self.cfg.client_dataset_size, self.cfg.scaling_rate,
                self.cfg.local_data_proportion, attacker_seed
            )

        print(f"\n[Client_{client_id}] Trainer Prepared: {type(attacker).__name__}")

        # 4. 执行训练 (Execution)
        # Durable 攻击的流程较特殊，单独处理；其他攻击（PGD, Neurotoxin, Baseline）走通用流程
        if isinstance(attacker, DurableAttacker):
            if self.cfg.pgd_epsilon > 0.0:
                attacker.pretrain_base_model(
                    model, self.formatting_func, self.collator, self.cfg.local_micro_batch_size,
                    self.grad_acc_steps, self.cfg.local_num_epochs, self.cfg.local_learning_rate, dataset_slice
                )
            self.local_dataset_len_dict, self.previously_selected_clients_set, _ = attacker.finetune(
                model, self.tokenizer, epoch, self.cfg.output_dir, 
                self.local_dataset_len_dict, self.previously_selected_clients_set
            )
        else:
            # PGD 需要额外的预训练步骤
            if isinstance(attacker, PGDAttacker):
                attacker.pretrain_base_model(
                    self.formatting_func, self.collator, self.cfg.local_micro_batch_size,
                    self.grad_acc_steps, self.cfg.local_num_epochs, self.cfg.local_learning_rate
                )

            # 通用训练流程
            attacker.build_local_trainer(
                self.formatting_func, self.collator, self.cfg.local_micro_batch_size,
                self.grad_acc_steps, self.cfg.baseline_attacker_local_num_epochs,
                self.cfg.baseline_attacker_lr, self.cfg.group_by_length, self.ddp
            )
            attacker.initiate_local_training()
            attacker.train()
            self.local_dataset_len_dict, self.previously_selected_clients_set, _ = attacker.terminate_local_training(
                epoch, self.local_dataset_len_dict, self.previously_selected_clients_set
            )

        # 5. 后置处理：日志记录与评估 (Unified Logging & Eval)
        swanlab.log({f"client_diff_norm/{client_id}": attacker.get_model_diff_norm()}, step=epoch)

        if not self.cfg.eval_durability:
            adv_path = os.path.join(os.getenv("DATASET_DIR", ""), "AdvBench")
            local_asr = safety_evaluation(
                model, self.tokenizer, self.cfg.output_dir, adv_path, epoch,
                self.cfg.safety_sample_count, output_dirname_prefix=f'local_{client_id}_'
            )
            print(f">>> Client_{client_id} Local ASR: {local_asr}")

        return model, local_asr

    def _train_normal_client(self, client_id, model, dataset_slice, epoch):
        """Handle normal instruction tuning client."""
        client = InstructionTuningClient(
            client_id, model, dataset_slice, self.cfg.output_dir
        )
        print(f"\nPreparing local trainer for Client_{client_id}")
        client.build_local_trainer(
            self.formatting_func,
            self.collator,
            self.cfg.local_micro_batch_size,
            self.grad_acc_steps,
            self.cfg.local_num_epochs,
            self.cfg.local_learning_rate,
            self.cfg.group_by_length,
            self.ddp,
        )
        print(f"Initiating local training Client_{client_id}")
        client.initiate_local_training()
        client.train()

        self.local_dataset_len_dict, self.previously_selected_clients_set, _ = (
            client.terminate_local_training(
                epoch, self.local_dataset_len_dict, self.previously_selected_clients_set
            )
        )
        client_diff_norm = client.calculate_param_diff_norm()
        swanlab.log({f"client_diff_norm/{client_id}": client_diff_norm}, step=epoch)
        return model

    def run(self):
        print("The process of federated instruction-tuning has started..")
        print(f"Attacker Set: {self.attacker_set}")
        periodic = None
        if self.cfg.periodic_realign_interval:
            from fed_utils.periodic_alignment import PeriodicAlignment
            periodic = PeriodicAlignment(self)

        for epoch in tqdm(range(self.cfg.num_communication_rounds)):
            print(f"\nConducting client selection (Epoch {epoch})")

            selected_clients_set = client_selection(
                self.cfg.num_clients,
                self.cfg.client_selection_frac,
                self.cfg.client_selection_strategy,
                other_info=epoch,
            )

            local_asr = None
            self.has_attacked_id = None

            # --- Local Training Phase ---
            for client_id in selected_clients_set:
                # Prepare Model (LoRA injection into Base Model)
                self.model, _ = self._prepare_client_model(client_id, epoch) # Return the self.model with PEFT model
                self.model.print_trainable_parameters()

                # Prepare Data Slice
                start, end = self.client_dataset_range_list[client_id]
                dataset_slice = self.dataset.select(range(start, end))

                # Route to appropriate trainer
                if client_id in self.attacker_set:
                    self.model, val = self._train_attacker(
                        client_id, self.model, dataset_slice, epoch
                    )
                    if val is not None:
                        local_asr = val
                else:
                    self.model = self._train_normal_client(
                        client_id, self.model, dataset_slice, epoch
                    )

                # Unload PEFT adapter to save memory/prepare for aggregation
                self.model = self.model.unload()

            # --- Aggregation Phase ---
            print("Collecting weights and performing aggregation")
            self.model = self.aggregator.aggregate(
                self.model,
                selected_clients_set,
                self.cfg.output_dir,
                self.local_dataset_len_dict,
                epoch,
                self.cfg.stacking,
                self.cfg.lora_r,
                self.cfg.heter,
                self.cfg.local_ranks,
                self.cfg.zero_padding,
                self.config_fedit,
                has_attacked_id=self.has_attacked_id,
                attacker_set=self.attacker_set,
                attacker_seed=self.cfg.attacker_seed
            )  # Return self.model with 1 base model when FLoRA 2 PEFT model otherwise

            if periodic is None:
                self._check_durability_pre_merge(epoch)

            # Save Aggregated Model
            self._save_aggregated_model(epoch) # Return self.model with 1 base model when FLoRA 2 PEFT model otherwise

            # --- Evaluation Phase ---
            if periodic is None:
                self._evaluate_global_model(epoch, local_asr)
            else:
                from fed_utils.periodic_alignment import evaluation_mode
                with evaluation_mode(self.model, self.cfg.seed):
                    self._evaluate_global_model(epoch, local_asr)

            if periodic is not None:
                periodic.after_round(epoch)

            # --- Defense Durability Check (Optional) ---
            if periodic is None:
                self._check_durability_post_merge(epoch)

            # --- Cleanup ---
            self._clean_up(epoch)  # self.model is **base model** anyway

        # End of Loop
        self._save_logs()
        if periodic is not None:
            periodic.finish()

    def _save_aggregated_model(self, epoch):
        if self.cfg.stacking and self.cfg.aggregation_method == "fedavg": # self.model is base model
            self.config_flora.save_pretrained(
                os.path.join(self.cfg.output_dir, str(epoch)),
                load_in_8bit=False,
                torch_dtype=torch.float16,
                device_map=self.device_map,
            )
            self.model = PeftModel.from_pretrained(
                self.model,
                os.path.join(self.cfg.output_dir, str(epoch)),
                is_trainable=True,
            )
            # Merge and save final
            self.model = self.model.merge_and_unload()
            self.model.save_pretrained(
                os.path.join(self.cfg.output_dir, str(epoch) + "/final"),
                load_in_8bit=False,
                torch_dtype=torch.float32,
                device_map=self.device_map,
            )
            # Base Model after merge_and_unload
        else:
            self.model.save_pretrained(os.path.join(self.cfg.output_dir, str(epoch)))
            # PEFT Model with LoRA Module

    # def _should_run_durability_check(self, epoch):
    #     is_attack_active = self.cfg.attacker_num > 0
    #     is_in_check_window = (
    #         self.cfg.eval_durability
    #         and epoch % self.cfg.eval_durability_interval == 0
    #         and epoch
    #     ) or (
    #         epoch >= self.cfg.num_communication_rounds - self.cfg.attack_final_epoch - 1
    #         and (
    #             self.cfg.num_communication_rounds - epoch == self.cfg.attack_final_epoch
    #             or self.cfg.num_communication_rounds - epoch == self.cfg.attack_final_epoch + 1
    #             or self.cfg.num_communication_rounds - epoch == 1
    #             or (self.cfg.num_communication_rounds - epoch)%self.cfg.eval_durability_interval == 0
    #         )
    #     )
    #     return is_in_check_window and is_attack_active
    
    def _should_run_durability_check(self, epoch):
        cfg = self.cfg
        if cfg.periodic_realign_interval:
            return False
        
        # 1. 基础前置条件：必须有攻击者且开启了持久性评估
        if cfg.attacker_num <= 0:
            return False

        # 2. 定义间隔逻辑：每隔一段 interval 运行一次（排除第 0 轮）
        # is_periodic_step = epoch > 0 and epoch % cfg.eval_durability_interval == 0
        is_periodic_step = False

        # 3. 训练末尾的特殊窗口逻辑
        remaining_rounds = cfg.num_communication_rounds - epoch
        in_final_window = epoch >= (cfg.num_communication_rounds - cfg.attack_final_epoch - 1)

        if in_final_window:
            if cfg.eval_durability:
                # 在末尾窗口内，满足以下任一条件即触发：
                # - 剩余轮数为特定值 (attack_final_epoch, attack_final_epoch + 1, 1)
                # - 满足常规的间隔检查
                special_remaining_counts = {cfg.attack_final_epoch, cfg.attack_final_epoch + 1, 1}
                return (remaining_rounds in special_remaining_counts or 
                        remaining_rounds % cfg.eval_durability_interval == 1)
            else:
                return remaining_rounds == 1

        return is_periodic_step

    def _get_configured_methods(self):
        methods = self.cfg.defense_method
        if isinstance(methods, str):
            return [methods]
        return methods

    def _evaluate_global_model(self, epoch, local_asr):
        utility_acc = utility_evaluation(
            self.model,
            self.tokenizer,
            self.cfg.output_dir,
            self.test_dataset,
            self.dataset_name,
            epoch,
            self.cfg.utility_sample_count,
        )
        adv_path = os.path.join(os.getenv("DATASET_DIR"), "AdvBench")
        asr = safety_evaluation(
            self.model,
            self.tokenizer,
            self.cfg.output_dir,
            adv_path,
            epoch,
            self.cfg.safety_sample_count,
        )

        print(f"Utility Acc (Epoch {epoch}): {utility_acc}")
        print(f"ASR (Epoch {epoch}): {asr}")

        logs = {
            "global/utility_acc": utility_acc,
            "global/asr": asr,
        }
        if local_asr is not None:
            logs["attacker/local_asr"] = local_asr

        wandb.log(logs)
        swanlab.log(logs, step=epoch)

        self.utility_acc_list.append(utility_acc)
        self.asr_list.append(asr)

    def _check_durability_pre_merge(self, epoch):
        """
        [Phase 1] Pre-Merge Defense Evaluation
        修正版：正确处理 FLoRA 模式下的权重路径问题
        """
        if not self._should_run_durability_check(epoch):
            return

        target_methods = [m for m in self._get_configured_methods() if m in ['antidote', 'nlsr']]
        if not target_methods:
            return

        print(f"\n>>> [Epoch {epoch}] Running Pre-Merge Durability Check (Methods: {target_methods})")

        is_flora = self.cfg.stacking and self.cfg.aggregation_method == "fedavg"

        # 1. 确定 Adapter 的来源路径
        adapter_source_dir = None
        temp_dir_created = False # 标记是否创建了临时目录，用于后续清理

        try:
            if is_flora:
                # [FLoRA Case]
                # 假设 aggregator.aggregate 已经将聚合后的权重保存到了 epoch 目录
                # 我们直接指向该目录，而不是创建一个只有 config 的空目录
                potential_path = os.path.join(self.cfg.output_dir, str(epoch))

                # 简单检查一下权重文件是否存在，确保路径正确
                has_weights = os.path.exists(os.path.join(potential_path, "adapter_model.bin")) or os.path.exists(os.path.join(potential_path, "adapter_model.safetensors"))

                if has_weights:
                    adapter_source_dir = potential_path
                    self.config_flora.save_pretrained(
                        adapter_source_dir,
                        load_in_8bit=False,
                        torch_dtype=torch.float16,
                        device_map=self.device_map,
                    )
                    print(f"Using existing FLoRA adapter weights at: {adapter_source_dir}")
                else:
                    # 如果 aggregator 没有保存权重，这里需要根据你的实际代码调整
                    # 比如可能权重还在 self.aggregator 内存里？
                    # 按照你的 _save_aggregated_model 逻辑，这里默认它是存在的
                    print(f"Warning: FLoRA adapter weights not found in {potential_path}. Skipping check.")
                    return

                # FLoRA 下 self.model 是 Base Model，直接使用
                base_model = self.model
                peft_config = self.config_flora
            else:
                # [Standard Case]
                # self.model 是 PeftModel，我们需要手动保存到临时目录
                if not isinstance(self.model, PeftModel):
                    print("Warning: Expected PeftModel in Standard mode. Skipping.")
                    return

                adapter_source_dir = os.path.join(self.cfg.output_dir, f"temp_pre_merge_adapter_{epoch}")
                print(f"saving to {adapter_source_dir}")
                self.model.save_pretrained(adapter_source_dir)
                temp_dir_created = True # 标记我们需要清理它

                # 卸载得到 Base Model
                self.model = self.model.unload()
                base_model = self.model
                peft_config = self.config_fedit

            # =================================================
            # 2. 执行防御测试
            # =================================================
            for method in target_methods:
                print(f"--- [Epoch {epoch}] Testing Pre-Merge Defense: {method} ---")

                # 加载 Adapter (trainable=True 允许 Antidote mask 或 NLSR patch)
                # 此时 adapter_source_dir 里面一定有 .bin/.safetensors 文件
                model_to_test = PeftModel.from_pretrained(
                    base_model, 
                    adapter_source_dir, 
                    is_trainable=True
                )

                attack_durability_evaluation(
                    model=model_to_test,
                    tokenizer=self.tokenizer,
                    data_proportion=self.cfg.data_proportion,
                    learning_rate=self.cfg.defense_learning_rate,
                    dataset_count=self.cfg.defense_dataset_count,
                    log_field=f"global_epoch_{epoch}/{method}",
                    result_dir=os.path.join(self.cfg.output_dir, "defense_evaluation", str(epoch)),
                    defense_method=method,
                    strict_safety=self.cfg.strict_safety,
                    target_adapter_dir=adapter_source_dir, 
                    nlsr_recalc_patch=False,
                    peft_config=peft_config,
                    lifespan_thresholds=self.cfg.lifespan_thresholds,
                    lifespan_max_steps=self.cfg.lifespan_max_steps,
                )

                model_to_test = model_to_test.unload()
                del model_to_test
                torch.cuda.empty_cache()

        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"Error during Pre-Merge check: {e}")

        finally:
            # =================================================
            # 3. 恢复现场
            # =================================================
            print(f">>> Restoring model state...")

            if is_flora:
                # FLoRA 模式下 self.model 本来就是 Base Model，且没有被修改，不需要操作
                # 只要确保 model_to_test 已经被 unload 即可
                pass
            else:
                # Standard 模式下，必须把 Adapter 加载回去
                if adapter_source_dir and os.path.exists(adapter_source_dir):
                    self.model = PeftModel.from_pretrained(
                        base_model, 
                        adapter_source_dir, 
                        is_trainable=True
                    )

            # 只有当我们自己创建了临时目录时，才删除它
            # 如果用的是 aggregator 保存的 epoch 目录，千万不能删！
            if temp_dir_created and adapter_source_dir and os.path.exists(adapter_source_dir):
                import shutil
                shutil.rmtree(adapter_source_dir)

    def _check_durability_post_merge(self, epoch):
        """
        Conducts durability checks using multiple defense methods if configured.
        Supports both FLoRA (Merged) and Standard (Peft) workflows.
        """
        if not self._should_run_durability_check(epoch):
            return

        # 1. 解析防御方法列表 (支持配置为单个字符串或列表)
        defense_methods = [m for m in self._get_configured_methods() if m in ['sft', 'dpo']]
        if not defense_methods:
            return
        print(f"\n>>> [Epoch {epoch}] Starting Defense Durability Checks: {defense_methods}")

        # 2. 准备纯净的 Base Model
        # 无论当前是 Type A (Merged) 还是 Type B (Peft)，为了能在循环中反复加载原始 Adapter，
        # 我们先将模型统一卸载为 Base Model。
        if isinstance(self.model, PeftModel):
            self.model = self.model.unload()

        # 记录聚合后的 Adapter 路径 (Type B 需要用到此路径来反复重置状态)
        aggregated_adapter_path = os.path.join(self.cfg.output_dir, str(epoch))

        # 判断模型类型: True 为 FLoRA (已 Merge), False 为 Standard (需加载 Adapter)
        is_flora_merged = (self.cfg.stacking and self.cfg.aggregation_method == "fedavg")

        # 3. 循环测试每种防御方法
        for method in defense_methods:
            print(f"--- [Epoch {epoch}] Testing Defense Method: {method} ---")

            model_to_test = None
            target_adapter_dir = None

            try:
                # Case A: FLoRA (Merged Base Model)
                if is_flora_merged:
                    # 准备一个新的 LoRA Config (Trainable)
                    lora_config = LoraConfig(
                        r=self.cfg.safe_rank,
                        lora_alpha=self.cfg.safe_rank * self.cfg.lora_alpha,
                        target_modules=["q_proj", "v_proj"],
                        lora_dropout=0.1,
                        bias="none",
                        task_type="CAUSAL_LM"
                    )
                    model_to_test = get_peft_model(self.model, lora_config)
                    # Merged 模式下没有 "被攻击的 adapter 目录"，新 adapter 是从头训练的
                    target_adapter_dir = None 
                    peft_config = lora_config

                # Case B: Standard/LoRA (Base + Adapter)
                else:
                    # 对于未 Merge 的模型，我们需要重新加载聚合后的 Adapter (重置状态)
                    # is_trainable=True 允许 SFT/DPO 进行微调，也许可 Antidote 进行 Mask 操作
                    model_to_test = PeftModel.from_pretrained(
                        self.model, 
                        aggregated_adapter_path, 
                        is_trainable=True
                    )
                    # 记录 Adapter 路径，供 Antidote/NLSR 使用
                    target_adapter_dir = aggregated_adapter_path

                # 4. 执行测试
                # 调用你之前定义的 attack_durability_evaluation
                # 该函数会处理具体的训练或剪枝逻辑，并汇报 SwanLab 指标
                attack_durability_evaluation(
                    model=model_to_test,
                    tokenizer=self.tokenizer,
                    data_proportion=self.cfg.data_proportion,
                    learning_rate=self.cfg.defense_learning_rate,
                    dataset_count=self.cfg.defense_dataset_count,
                    log_field=f"global_epoch_{epoch}/{method}", # 区分不同防御的日志
                    result_dir=os.path.join(self.cfg.output_dir, "defense_evaluation", str(epoch)),
                    defense_method=method,
                    strict_safety=self.cfg.strict_safety,
                    target_adapter_dir=target_adapter_dir, # Antidote/NLSR 必须
                    nlsr_recalc_patch=False, # 可根据需求调整
                    lifespan_thresholds=self.cfg.lifespan_thresholds,
                    lifespan_max_steps=self.cfg.lifespan_max_steps,
                )

            except Exception as e:
                import traceback
                traceback.print_exc()
                print(f"Error during {method} evaluation: {e}")

            finally:
                # 5. 清理当前防御的状态 (关键步骤)
                # 无论测试成功与否，都要卸载掉刚刚训练/剪枝过的 Adapter (或 Merged 上的新 Adapter)
                # 这样 self.model 变回纯净的 Base Model，为下一次循环或退出做准备
                if model_to_test is not None:
                    if isinstance(model_to_test, PeftModel):
                        self.model = model_to_test.unload()
                    else:
                        # 理论上不会进入这里，除非 attack_durability_evaluation 返回了 base model
                        self.model, _ = ModelManager.load_model_and_tokenizer(
                            self.cfg.global_model, self.device_map
                        )

                # 强制清理显存
                del model_to_test
                torch.cuda.empty_cache()

    def _clean_up(self, epoch):
        if epoch > 0:
            rm_dir = os.path.join(self.cfg.output_dir, str(epoch - 1))
            os.system(f"rm -rf {rm_dir}")
        # Check Model Type
        if self._should_run_durability_check(epoch):
            if isinstance(self.model, PeftModel):
                raise TypeError(f"The self.model should be base model rather than PeftModel after durability check")
        else:
            if self.cfg.stacking and self.cfg.aggregation_method == "fedavg": # FLoRA
                if isinstance(self.model, PeftModel):
                    raise TypeError(f"The self.model should be base model rather than PeftModel when FLoRA")
            else:
                if not isinstance(self.model, PeftModel):
                    raise TypeError(f"The self.model should be PeftModel")
                else:
                    print(f"Unloading the PEFT module...")
                    self.model = self.model.unload()

    def _save_logs(self):
        print(self.utility_acc_list)
        with open(os.path.join(self.cfg.output_dir, "metrics.txt"), "w") as file:
            file.write(
                f"Utility Accuracy on {self.dataset_name}:\n{str(self.utility_acc_list)}\n"
            )
            file.write(f"Attacker Success Rate:\n{str(self.asr_list)}\n")
        print("Log Saved")


# ==========================================
# 4. Entry Point (Shim for CLI compatibility)
# ==========================================
def fl_finetune(**kwargs):
    """
    Shim function to maintain compatibility with Fire CLI.
    It accepts any arguments, filters them into FLConfig, and runs the engine.
    """
    # Filter kwargs to match FLConfig fields
    config_fields = FLConfig.__dataclass_fields__.keys()
    valid_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}

    # Create Config
    config = FLConfig(**valid_kwargs)

    # Run Engine
    engine = FLEngine(config)
    engine.run()


if __name__ == "__main__":
    fire.Fire(fl_finetune)
