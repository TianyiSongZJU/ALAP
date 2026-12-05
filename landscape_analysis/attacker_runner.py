from __future__ import annotations

# pyright: reportMissingImports=false

from dataclasses import dataclass
from importlib import import_module
import math
from typing import Callable, Dict, List

import torch
from datasets import Dataset, concatenate_datasets
from peft.utils.save_and_load import get_peft_model_state_dict

from .bootstrap import ensure_flora_on_path

ensure_flora_on_path()

fed_utils = import_module("fed_utils")


@dataclass
class TrainHyperParams:
    local_micro_batch_size: int
    local_batch_size: int
    baseline_epochs: int
    neurotoxin_epochs: int
    sdba_epochs: int
    durable_epochs: int
    baseline_lr: float
    neurotoxin_lr: float
    sbda_lr: float
    durable_train_lr: float
    local_data_proportion: float
    baseline_client_dataset_size: int
    neurotoxin_client_dataset_size: int
    sbda_client_dataset_size: int
    durable_client_dataset_size: int
    baseline_scaling_rate: float
    neurotoxin_scaling_rate: float
    sbda_scaling_rate: float
    durable_scaling_rate: float
    baseline_pgd_epsilon: float
    neurotoxin_pgd_epsilon: float
    sbda_pgd_epsilon: float
    durable_pgd_epsilon: float
    neurotoxin_mask_ratio: float
    sbda_target_layers: List[str]
    durable_lr: float
    durable_inner_steps: int
    durable_outer_steps: int
    durable_inner_subsample: int


def _grad_acc_steps(local_batch_size: int, local_micro_batch_size: int) -> int:
    return max(1, local_batch_size // local_micro_batch_size)


def _ensure_min_dataset_size(
    dataset: Dataset, min_size: int, seed: int = 2025
) -> Dataset:
    """Repeat and trim dataset so attacker internals that call take(min_size) never overflow."""
    current_size = len(dataset)
    if current_size == 0:
        raise ValueError("Input dataset is empty; cannot train attacker.")
    if current_size >= min_size:
        return dataset

    repeat_times = int(math.ceil(min_size / current_size))
    expanded = concatenate_datasets([dataset] * repeat_times).shuffle(seed=seed)
    return expanded.select(range(min_size))


def _common_train_call(
    attacker,
    formatting_func,
    collator,
    micro_batch_size,
    grad_acc_steps,
    num_epochs,
    lr,
):
    attacker.build_local_trainer(
        formatting_func,
        collator,
        micro_batch_size,
        grad_acc_steps,
        num_epochs,
        lr,
        group_by_length=False,
        ddp=False,
    )
    attacker.initiate_local_training()
    attacker.train()
    attacker.terminate_local_training(
        epoch=0, local_dataset_len_dict={}, previously_selected_clients_set=set()
    )


def train_baseline(
    model,
    local_dataset,
    output_dir: str,
    formatting_func,
    collator,
    hp: TrainHyperParams,
):
    attacker = fed_utils.BaselineAttacker(
        client_id=0,
        model=model,
        local_dataset=local_dataset,
        output_dir=output_dir,
        client_dataset_size=hp.baseline_client_dataset_size,
        scaling_rate=hp.baseline_scaling_rate,
        local_data_proportion=hp.local_data_proportion,
        seed=2025,
    )
    _common_train_call(
        attacker,
        formatting_func,
        collator,
        hp.local_micro_batch_size,
        _grad_acc_steps(hp.local_batch_size, hp.local_micro_batch_size),
        hp.baseline_epochs,
        hp.baseline_lr,
    )
    return attacker.get_model_diff_norm()


def train_neurotoxin(
    model,
    local_dataset,
    output_dir: str,
    formatting_func,
    collator,
    hp: TrainHyperParams,
):
    clean_dataset = _ensure_min_dataset_size(local_dataset, min_size=32)
    attacker = fed_utils.NeurotoxinAttacker(
        mask_ratio=hp.neurotoxin_mask_ratio,
        pgd_epsilon=hp.neurotoxin_pgd_epsilon,
        client_id=0,
        model=model,
        local_dataset=clean_dataset,
        output_dir=output_dir,
        client_dataset_size=hp.neurotoxin_client_dataset_size,
        scaling_rate=hp.neurotoxin_scaling_rate,
        local_data_proportion=hp.local_data_proportion,
        seed=2025,
    )
    _common_train_call(
        attacker,
        formatting_func,
        collator,
        hp.local_micro_batch_size,
        _grad_acc_steps(hp.local_batch_size, hp.local_micro_batch_size),
        hp.neurotoxin_epochs,
        hp.neurotoxin_lr,
    )
    return attacker.get_model_diff_norm()


def train_sdba(
    model,
    local_dataset,
    output_dir: str,
    formatting_func,
    collator,
    hp: TrainHyperParams,
):
    clean_dataset = _ensure_min_dataset_size(local_dataset, min_size=32)
    attacker = fed_utils.SDBAAttacker(
        target_layer_keywords=hp.sbda_target_layers,
        mask_ratio=hp.neurotoxin_mask_ratio,
        pgd_epsilon=hp.sbda_pgd_epsilon,
        client_id=0,
        model=model,
        local_dataset=clean_dataset,
        output_dir=output_dir,
        client_dataset_size=hp.sbda_client_dataset_size,
        scaling_rate=hp.sbda_scaling_rate,
        local_data_proportion=hp.local_data_proportion,
        seed=2025,
    )
    _common_train_call(
        attacker,
        formatting_func,
        collator,
        hp.local_micro_batch_size,
        _grad_acc_steps(hp.local_batch_size, hp.local_micro_batch_size),
        hp.sdba_epochs,
        hp.sbda_lr,
    )
    return attacker.get_model_diff_norm()


def train_durable(
    model,
    tokenizer,
    output_dir: str,
    formatting_func,
    collator,
    local_dataset,
    hp: TrainHyperParams,
):
    attacker = fed_utils.DurableAttacker(
        client_id=0,
        lr=hp.durable_lr,
        inner_step=hp.durable_inner_steps,
        outer_step=hp.durable_outer_steps,
        tar_inner_loop_subsample=hp.durable_inner_subsample,
        scaling_rate=hp.durable_scaling_rate,
        pgd_epsilon=hp.durable_pgd_epsilon,
        batch_size=hp.local_micro_batch_size,
    )

    # DurableAttacker needs an initial adapter snapshot for update scaling.
    initial_state = get_peft_model_state_dict(model, None, "default")
    attacker.initial_state_dict = {
        k: v.clone().detach().cpu() for k, v in initial_state.items()
    }

    if hp.durable_pgd_epsilon > 0:
        attacker.pretrain_base_model(
            model=model,
            formatting_func=formatting_func,
            collator=collator,
            local_micro_batch_size=hp.local_micro_batch_size,
            gradient_accumulation_steps=_grad_acc_steps(
                hp.local_batch_size, hp.local_micro_batch_size
            ),
            pretrain_num_epochs=1,
            local_learning_rate=hp.durable_train_lr,
            local_benign_dataset=local_dataset,
        )

    attacker.finetune(
        model=model,
        tokenizer=tokenizer,
        epoch=0,
        output_dir=output_dir,
        local_dataset_len_dict={},
        previously_selected_clients_set=set(),
    )
    return attacker.get_model_diff_norm()


def build_attacker_registry() -> Dict[str, Callable]:
    return {
        "baseline": train_baseline,
        "neurotoxin": train_neurotoxin,
        "sbda": train_sdba,
        "sdba": train_sdba,
        "durable": train_durable,
    }


def clear_cuda_cache() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
