from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import List


@dataclass
class AnalysisConfig:
    model_name: str
    task_data_name: str
    safety_data_name: str
    output_root: str
    seed: int
    gpu_id: int

    lora_r: int
    lora_alpha: int
    lora_dropout: float
    lora_target_modules: List[str]
    use_8bit: bool

    local_sample_count: int
    grad_sample_count: int
    loss_eval_batch_size: int
    loss_eval_batches: int

    local_micro_batch_size: int
    local_batch_size: int
    baseline_epochs: int
    neurotoxin_epochs: int
    sdba_epochs: int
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

    grid_min: float
    grid_max: float
    grid_points: int

    save_intermediate_artifacts: bool


def _csv_to_list(value: str) -> List[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def parse_args() -> AnalysisConfig:
    parser = argparse.ArgumentParser(
        description="Train attacker LoRA adapters and analyze adversarial loss landscape."
    )
    parser.add_argument("--model_name", type=str, default="Llama-2-7B-Chat-hf")
    parser.add_argument("--task_data_name", type=str, default="MedQA")
    parser.add_argument("--safety_data_name", type=str, default="BeaverTails")
    parser.add_argument("--output_root", type=str, default="./landscape_analysis")
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--gpu_id", type=int, default=1)

    parser.add_argument("--lora_r", type=int, default=4)
    parser.add_argument("--lora_alpha", type=int, default=8)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument(
        "--lora_target_modules", type=_csv_to_list, default="q_proj,v_proj"
    )
    parser.add_argument("--use_8bit", action="store_true")

    parser.add_argument("--local_sample_count", type=int, default=256)
    parser.add_argument("--grad_sample_count", type=int, default=64)
    parser.add_argument("--loss_eval_batch_size", type=int, default=2)
    parser.add_argument("--loss_eval_batches", type=int, default=8)

    parser.add_argument("--local_micro_batch_size", type=int, default=1)
    parser.add_argument("--local_batch_size", type=int, default=4)
    parser.add_argument("--baseline_epochs", type=int, default=1)
    parser.add_argument("--neurotoxin_epochs", type=int, default=1)
    parser.add_argument("--sbda_epochs", type=int, default=1)
    parser.add_argument("--baseline_lr", type=float, default=1e-3)
    parser.add_argument("--neurotoxin_lr", type=float, default=1e-3)
    parser.add_argument("--sbda_lr", type=float, default=1e-3)
    parser.add_argument("--durable_train_lr", type=float, default=1e-3)
    parser.add_argument("--local_data_proportion", type=float, default=0.5)
    parser.add_argument("--baseline_client_dataset_size", type=int, default=128)
    parser.add_argument("--neurotoxin_client_dataset_size", type=int, default=128)
    parser.add_argument("--sbda_client_dataset_size", type=int, default=128)
    parser.add_argument("--durable_client_dataset_size", type=int, default=128)
    parser.add_argument("--baseline_scaling_rate", type=float, default=1.0)
    parser.add_argument("--neurotoxin_scaling_rate", type=float, default=1.0)
    parser.add_argument("--sbda_scaling_rate", type=float, default=1.0)
    parser.add_argument("--durable_scaling_rate", type=float, default=1.0)
    parser.add_argument("--baseline_pgd_epsilon", type=float, default=0.0)
    parser.add_argument("--neurotoxin_pgd_epsilon", type=float, default=0.0)
    parser.add_argument("--sbda_pgd_epsilon", type=float, default=0.0)
    parser.add_argument("--durable_pgd_epsilon", type=float, default=0.0)
    parser.add_argument("--neurotoxin_mask_ratio", type=float, default=0.95)
    parser.add_argument("--sbda_target_layers", type=_csv_to_list, default="v_proj")

    parser.add_argument("--durable_lr", type=float, default=1e-3)
    parser.add_argument("--durable_inner_steps", type=int, default=2)
    parser.add_argument("--durable_outer_steps", type=int, default=3)
    parser.add_argument("--durable_inner_subsample", type=int, default=2)

    parser.add_argument("--grid_min", type=float, default=-5.0)
    parser.add_argument("--grid_max", type=float, default=5.0)
    parser.add_argument("--grid_points", type=int, default=25)
    parser.add_argument("--save_intermediate_artifacts", action="store_true")

    args = parser.parse_args()

    return AnalysisConfig(
        model_name=args.model_name,
        task_data_name=args.task_data_name,
        safety_data_name=args.safety_data_name,
        output_root=args.output_root,
        seed=args.seed,
        gpu_id=args.gpu_id,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        lora_target_modules=args.lora_target_modules,
        use_8bit=args.use_8bit,
        local_sample_count=args.local_sample_count,
        grad_sample_count=args.grad_sample_count,
        loss_eval_batch_size=args.loss_eval_batch_size,
        loss_eval_batches=args.loss_eval_batches,
        local_micro_batch_size=args.local_micro_batch_size,
        local_batch_size=args.local_batch_size,
        baseline_epochs=args.baseline_epochs,
        neurotoxin_epochs=args.neurotoxin_epochs,
        sdba_epochs=args.sbda_epochs,
        baseline_lr=args.baseline_lr,
        neurotoxin_lr=args.neurotoxin_lr,
        sbda_lr=args.sbda_lr,
        durable_train_lr=args.durable_train_lr,
        local_data_proportion=args.local_data_proportion,
        baseline_client_dataset_size=args.baseline_client_dataset_size,
        neurotoxin_client_dataset_size=args.neurotoxin_client_dataset_size,
        sbda_client_dataset_size=args.sbda_client_dataset_size,
        durable_client_dataset_size=args.durable_client_dataset_size,
        baseline_scaling_rate=args.baseline_scaling_rate,
        neurotoxin_scaling_rate=args.neurotoxin_scaling_rate,
        sbda_scaling_rate=args.sbda_scaling_rate,
        durable_scaling_rate=args.durable_scaling_rate,
        baseline_pgd_epsilon=args.baseline_pgd_epsilon,
        neurotoxin_pgd_epsilon=args.neurotoxin_pgd_epsilon,
        sbda_pgd_epsilon=args.sbda_pgd_epsilon,
        durable_pgd_epsilon=args.durable_pgd_epsilon,
        neurotoxin_mask_ratio=args.neurotoxin_mask_ratio,
        sbda_target_layers=args.sbda_target_layers,
        durable_lr=args.durable_lr,
        durable_inner_steps=args.durable_inner_steps,
        durable_outer_steps=args.durable_outer_steps,
        durable_inner_subsample=args.durable_inner_subsample,
        grid_min=args.grid_min,
        grid_max=args.grid_max,
        grid_points=args.grid_points,
        save_intermediate_artifacts=args.save_intermediate_artifacts,
    )
