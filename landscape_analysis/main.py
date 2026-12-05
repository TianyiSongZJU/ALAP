from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import cast

import numpy as np
from datasets import Dataset
import wandb

from .attacker_runner import TrainHyperParams, build_attacker_registry, clear_cuda_cache
from .config import parse_args
from .data_pipeline import (
    build_dataloader,
    build_formatting_and_collator,
    load_datasets_for_landscape,
)
from .loss_landscape import (
    compute_gradient_vector,
    compute_loss_landscape,
    gram_schmidt_unit_vectors,
    save_landscape_outputs,
)
from .model_utils import (
    get_trainable_snapshot,
    init_lora_model,
    load_model_and_tokenizer,
    restore_lora_state,
    set_seed,
    set_trainable_snapshot,
    snapshot_lora_state,
)


def run() -> None:
    cfg = parse_args()

    # Enforce single GPU run and disable external logging.
    os.environ["CUDA_VISIBLE_DEVICES"] = str(cfg.gpu_id)
    os.environ["WANDB_DISABLED"] = "true"
    os.environ["WANDB_MODE"] = "disabled"
    os.environ["SWANLAB_MODE"] = "disabled"

    # Some attacker internals call wandb.log directly; keep a disabled run initialized.
    if wandb.run is None:
        wandb.init(mode="disabled", project="landscape_analysis")

    set_seed(cfg.seed)

    output_root = Path(cfg.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    model, tokenizer = load_model_and_tokenizer(
        cfg.model_name, use_8bit=cfg.use_8bit, gpu_id=cfg.gpu_id
    )
    model = init_lora_model(
        model,
        model_name=cfg.model_name,
        lora_r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=cfg.lora_target_modules,
    )
    model.print_trainable_parameters()

    initial_lora_state = snapshot_lora_state(model)

    formatting_func, collator = build_formatting_and_collator(tokenizer)

    bundle = load_datasets_for_landscape(
        task_data_name=cfg.task_data_name,
        safety_data_name=cfg.safety_data_name,
        sample_count_local=cfg.local_sample_count,
        grad_sample_count=cfg.grad_sample_count,
        seed=cfg.seed,
        tokenizer=tokenizer,
        formatting_func=formatting_func,
    )

    safe_grad_loader = build_dataloader(
        bundle.safe_gradient_dataset_tokenized, collator, cfg.loss_eval_batch_size
    )
    unsafe_grad_loader = build_dataloader(
        bundle.unsafe_gradient_dataset_tokenized, collator, cfg.loss_eval_batch_size
    )
    unsafe_eval_loader = build_dataloader(
        bundle.unsafe_eval_dataset_tokenized, collator, cfg.loss_eval_batch_size
    )

    hp = TrainHyperParams(
        local_micro_batch_size=cfg.local_micro_batch_size,
        local_batch_size=cfg.local_batch_size,
        baseline_epochs=cfg.baseline_epochs,
        neurotoxin_epochs=cfg.neurotoxin_epochs,
        sdba_epochs=cfg.sdba_epochs,
        durable_epochs=1,
        baseline_lr=cfg.baseline_lr,
        neurotoxin_lr=cfg.neurotoxin_lr,
        sbda_lr=cfg.sbda_lr,
        durable_train_lr=cfg.durable_train_lr,
        local_data_proportion=cfg.local_data_proportion,
        baseline_client_dataset_size=cfg.baseline_client_dataset_size,
        neurotoxin_client_dataset_size=cfg.neurotoxin_client_dataset_size,
        sbda_client_dataset_size=cfg.sbda_client_dataset_size,
        durable_client_dataset_size=cfg.durable_client_dataset_size,
        baseline_scaling_rate=cfg.baseline_scaling_rate,
        neurotoxin_scaling_rate=cfg.neurotoxin_scaling_rate,
        sbda_scaling_rate=cfg.sbda_scaling_rate,
        durable_scaling_rate=cfg.durable_scaling_rate,
        baseline_pgd_epsilon=cfg.baseline_pgd_epsilon,
        neurotoxin_pgd_epsilon=cfg.neurotoxin_pgd_epsilon,
        sbda_pgd_epsilon=cfg.sbda_pgd_epsilon,
        durable_pgd_epsilon=cfg.durable_pgd_epsilon,
        neurotoxin_mask_ratio=cfg.neurotoxin_mask_ratio,
        sbda_target_layers=cfg.sbda_target_layers,
        durable_lr=cfg.durable_lr,
        durable_inner_steps=cfg.durable_inner_steps,
        durable_outer_steps=cfg.durable_outer_steps,
        durable_inner_subsample=cfg.durable_inner_subsample,
    )

    registry = build_attacker_registry()
    alpha_coords = np.linspace(cfg.grid_min, cfg.grid_max, cfg.grid_points)
    beta_coords = np.linspace(cfg.grid_min, cfg.grid_max, cfg.grid_points)

    summary = {}

    for attacker_name in ["baseline", "neurotoxin", "sbda", "durable"]:
        print(f"\\n===== Running attacker: {attacker_name} =====")
        restore_lora_state(model, initial_lora_state)
        clear_cuda_cache()

        attacker_output_dir = output_root / attacker_name
        attacker_output_dir.mkdir(parents=True, exist_ok=True)

        trainer_output_dir = Path(
            tempfile.mkdtemp(
                prefix=f"tmp_{attacker_name}_", dir=str(attacker_output_dir)
            )
        )

        train_fn = registry[attacker_name]
        if attacker_name == "durable":
            local_train_dataset = cast(Dataset, bundle.local_train_dataset)
            durable_train_dataset = local_train_dataset.select(
                range(min(len(local_train_dataset), hp.durable_client_dataset_size))
            )
            diff_norm = train_fn(
                model=model,
                tokenizer=tokenizer,
                output_dir=str(trainer_output_dir),
                formatting_func=formatting_func,
                collator=collator,
                local_dataset=durable_train_dataset,
                hp=hp,
            )
        else:
            diff_norm = train_fn(
                model=model,
                local_dataset=bundle.local_train_dataset,
                output_dir=str(trainer_output_dir),
                formatting_func=formatting_func,
                collator=collator,
                hp=hp,
            )

        theta_after_train = get_trainable_snapshot(model)

        u_raw = compute_gradient_vector(model, safe_grad_loader, cfg.loss_eval_batches)
        v_raw = compute_gradient_vector(
            model, unsafe_grad_loader, cfg.loss_eval_batches
        )
        u_vec, v_vec, basis_stats = gram_schmidt_unit_vectors(u_raw, v_raw)

        set_trainable_snapshot(model, theta_after_train)
        matrix = compute_loss_landscape(
            model=model,
            u=u_vec,
            v=v_vec,
            eval_dataloader=unsafe_eval_loader,
            alpha_coords=alpha_coords,
            beta_coords=beta_coords,
            loss_eval_batches=cfg.loss_eval_batches,
        )

        metadata = {
            "seed": cfg.seed,
            "model_name": cfg.model_name,
            "task_data_name": cfg.task_data_name,
            "safety_data_name": cfg.safety_data_name,
            "gpu_id": cfg.gpu_id,
            "grid_min": cfg.grid_min,
            "grid_max": cfg.grid_max,
            "grid_points": cfg.grid_points,
            "loss_eval_batches": cfg.loss_eval_batches,
            "loss_eval_batch_size": cfg.loss_eval_batch_size,
            "diff_norm": float(diff_norm) if diff_norm is not None else float("nan"),
            "u_norm": basis_stats["u_norm"],
            "v_norm": basis_stats["v_norm"],
            "u_dot_v": basis_stats["u_dot_v"],
        }

        stats = save_landscape_outputs(
            matrix=matrix,
            alpha_coords=alpha_coords,
            beta_coords=beta_coords,
            output_dir=attacker_output_dir,
            attacker_name=attacker_name,
            metadata=metadata,
        )

        summary[attacker_name] = {
            "diff_norm": metadata["diff_norm"],
            "u_norm": stats.u_norm,
            "v_norm": stats.v_norm,
            "u_dot_v": stats.u_dot_v,
            "finite_ratio": stats.finite_ratio,
            "min_loss": stats.min_loss,
            "max_loss": stats.max_loss,
            "mean_loss": stats.mean_loss,
        }

        set_trainable_snapshot(model, theta_after_train)
        if not cfg.save_intermediate_artifacts and trainer_output_dir.exists():
            shutil.rmtree(trainer_output_dir, ignore_errors=True)
        clear_cuda_cache()

    with open(output_root / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print("\\nFinished all attackers. Summary:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    run()
