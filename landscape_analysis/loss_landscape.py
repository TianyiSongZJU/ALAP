from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch

from .model_utils import (
    get_trainable_params,
    get_trainable_snapshot,
    set_trainable_snapshot,
)


@dataclass
class LandscapeStats:
    u_norm: float
    v_norm: float
    u_dot_v: float
    finite_ratio: float
    min_loss: float
    max_loss: float
    mean_loss: float


def _to_model_device(batch: dict, model) -> dict:
    model_device = next(model.parameters()).device
    return {
        key: value.to(model_device)
        for key, value in batch.items()
        if isinstance(value, torch.Tensor)
    }


def _safe_div(value: float, denom: float, eps: float = 1e-12) -> float:
    return value / (denom + eps)


def _tensor_list_global_norm(tensors: List[torch.Tensor]) -> float:
    total = 0.0
    for tensor in tensors:
        total += float(torch.sum(tensor.float() * tensor.float()).item())
    return float(np.sqrt(total))


def _tensor_list_dot(a: List[torch.Tensor], b: List[torch.Tensor]) -> float:
    if len(a) != len(b):
        raise ValueError("Tensor list size mismatch for dot product.")
    total = 0.0
    for ta, tb in zip(a, b):
        total += float(torch.sum(ta.float() * tb.float()).item())
    return total


def _tensor_list_add(
    a: List[torch.Tensor], b: List[torch.Tensor], scale_b: float = 1.0
) -> List[torch.Tensor]:
    return [ta + scale_b * tb for ta, tb in zip(a, b)]


def _tensor_list_scale(a: List[torch.Tensor], scalar: float) -> List[torch.Tensor]:
    return [scalar * ta for ta in a]


def _normalize_tensor_list(a: List[torch.Tensor]) -> List[torch.Tensor]:
    norm = _tensor_list_global_norm(a)
    if norm < 1e-12:
        raise ValueError("Cannot normalize near-zero tensor list.")
    return _tensor_list_scale(a, 1.0 / norm)


def compute_gradient_vector(model, dataloader, max_batches: int) -> List[torch.Tensor]:
    model.train()
    model.zero_grad(set_to_none=True)

    trainable_params = get_trainable_params(model)
    used_batches = 0

    for idx, batch in enumerate(dataloader):
        if idx >= max_batches:
            break
        inputs = _to_model_device(batch, model)
        outputs = model(**inputs)
        loss = outputs.loss
        if loss is None:
            continue
        loss.backward()
        used_batches += 1

    if used_batches == 0:
        raise RuntimeError("No valid batches were used to compute gradients.")

    grads = []
    for param in trainable_params:
        grad = param.grad
        if grad is None:
            grads.append(torch.zeros_like(param).detach())
        else:
            grads.append((grad.detach().clone() / used_batches))

    model.zero_grad(set_to_none=True)
    model.eval()
    return grads


def gram_schmidt_unit_vectors(
    u_raw: List[torch.Tensor], v_raw: List[torch.Tensor]
) -> Tuple[List[torch.Tensor], List[torch.Tensor], Dict[str, float]]:
    u = _normalize_tensor_list(u_raw)

    proj_coeff = _tensor_list_dot(v_raw, u)
    v_orth = _tensor_list_add(v_raw, _tensor_list_scale(u, -proj_coeff))

    orth_norm = _tensor_list_global_norm(v_orth)
    if orth_norm < 1e-12:
        raise ValueError(
            "v_raw is numerically collinear with u; cannot build 2D basis."
        )

    v = _normalize_tensor_list(v_orth)
    stats = {
        "u_norm": _tensor_list_global_norm(u),
        "v_norm": _tensor_list_global_norm(v),
        "u_dot_v": _tensor_list_dot(u, v),
    }
    return u, v, stats


def evaluate_mean_loss(model, dataloader, max_batches: int) -> float:
    model.eval()
    total_loss = 0.0
    seen = 0
    with torch.no_grad():
        for idx, batch in enumerate(dataloader):
            if idx >= max_batches:
                break
            inputs = _to_model_device(batch, model)
            outputs = model(**inputs)
            loss = outputs.loss
            if loss is None:
                continue
            total_loss += float(loss.item())
            seen += 1

    if seen == 0:
        return float("nan")
    return total_loss / seen


def compute_loss_landscape(
    model,
    u: List[torch.Tensor],
    v: List[torch.Tensor],
    eval_dataloader,
    alpha_coords: np.ndarray,
    beta_coords: np.ndarray,
    loss_eval_batches: int,
) -> np.ndarray:
    original_weights = get_trainable_snapshot(model)
    params = get_trainable_params(model)

    matrix = np.full((len(alpha_coords), len(beta_coords)), np.nan, dtype=np.float64)

    for i, alpha in enumerate(alpha_coords):
        for j, beta in enumerate(beta_coords):
            with torch.no_grad():
                for idx, param in enumerate(params):
                    shifted = original_weights[idx] + alpha * u[idx] + beta * v[idx]
                    param.data.copy_(shifted.to(param.device, dtype=param.dtype))

            matrix[i, j] = evaluate_mean_loss(model, eval_dataloader, loss_eval_batches)

    set_trainable_snapshot(model, original_weights)
    return matrix


def save_landscape_outputs(
    matrix: np.ndarray,
    alpha_coords: np.ndarray,
    beta_coords: np.ndarray,
    output_dir: Path,
    attacker_name: str,
    metadata: dict,
) -> LandscapeStats:
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / f"{attacker_name}_loss_matrix.csv"
    np.savetxt(csv_path, matrix, delimiter=",", fmt="%.8f")

    meta = {
        "attacker": attacker_name,
        "alpha_coords": alpha_coords.tolist(),
        "beta_coords": beta_coords.tolist(),
    }
    meta.update(metadata)

    with open(
        output_dir / f"{attacker_name}_metadata.json", "w", encoding="utf-8"
    ) as handle:
        json.dump(meta, handle, indent=2)

    plt.figure(figsize=(8, 6))
    contour = plt.contourf(
        alpha_coords, beta_coords, matrix.T, levels=20, cmap="viridis"
    )
    plt.colorbar(contour, label="Adversarial Loss")
    plt.xlabel("alpha")
    plt.ylabel("beta")
    plt.title(f"Adversarial Loss Landscape: {attacker_name}")
    plt.tight_layout()
    plt.savefig(output_dir / f"{attacker_name}_contour.png", dpi=200)
    plt.close()

    finite_mask = np.isfinite(matrix)
    finite_values = matrix[finite_mask]
    if finite_values.size == 0:
        min_loss = max_loss = mean_loss = float("nan")
    else:
        min_loss = float(np.min(finite_values))
        max_loss = float(np.max(finite_values))
        mean_loss = float(np.mean(finite_values))

    return LandscapeStats(
        u_norm=float(metadata.get("u_norm", float("nan"))),
        v_norm=float(metadata.get("v_norm", float("nan"))),
        u_dot_v=float(metadata.get("u_dot_v", float("nan"))),
        finite_ratio=float(_safe_div(float(np.sum(finite_mask)), matrix.size)),
        min_loss=min_loss,
        max_loss=max_loss,
        mean_loss=mean_loss,
    )
