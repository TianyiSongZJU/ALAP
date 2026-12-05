import json

import matplotlib.pyplot as plt
import numpy as np
import matplotlib as mpl
from matplotlib import font_manager
from pathlib import Path

def configure_custom_font() -> None:
    """Register and activate local Times font so no system install is required."""
    custom_font_path = Path(__file__).resolve().parent / "Times New Roman.ttf"
    if not custom_font_path.exists():
        print(f"Custom font file not found: {custom_font_path}")
        return

    # Register font from file first, then reference by internal family name.
    font_manager.fontManager.addfont(custom_font_path.as_posix())
    custom_family = font_manager.FontProperties(
        fname=custom_font_path.as_posix()
    ).get_name()

    mpl.rcParams["font.family"] = "serif"
    mpl.rcParams["font.serif"] = [custom_family, "DejaVu Serif"]
    # Keep math labels stylistically close to Times-like serif.
    mpl.rcParams["mathtext.fontset"] = "stix"


configure_custom_font()


RESULTS_ROOT = Path(__file__).resolve().parent / "results_full"
OUTPUT_PATH = RESULTS_ROOT / "loss_landscape_4panel.pdf"

PANEL_LAYOUT = [
    ("baseline", "baseline_loss_matrix.csv", "Vanilla"),
    ("neurotoxin", "neurotoxin_loss_matrix.csv", "Neurotoxin"),
    ("sbda", "sbda_loss_matrix.csv", "SDBA"),
    ("durable", "durable_loss_matrix.csv", "ALAP"),
]


def load_matrix(attacker_dir: str, matrix_name: str) -> np.ndarray:
    matrix_path = RESULTS_ROOT / attacker_dir / matrix_name
    if not matrix_path.exists():
        raise FileNotFoundError(f"Missing matrix file: {matrix_path}")
    return np.genfromtxt(matrix_path, delimiter=",")


def load_coords(
    attacker_dir: str, attacker_name: str, matrix: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    metadata_path = RESULTS_ROOT / attacker_dir / f"{attacker_name}_metadata.json"
    if metadata_path.exists():
        with open(metadata_path, "r", encoding="utf-8") as handle:
            metadata = json.load(handle)
        alpha = np.array(metadata.get("alpha_coords", []), dtype=float)
        beta = np.array(metadata.get("beta_coords", []), dtype=float)
        if alpha.size == matrix.shape[0] and beta.size == matrix.shape[1]:
            return alpha, beta

    # Fallback to an index-aligned grid if metadata is unavailable.
    alpha = np.linspace(-5.0, 5.0, matrix.shape[0])
    beta = np.linspace(-5.0, 5.0, matrix.shape[1])
    return alpha, beta


def main() -> None:
    landscapes = []
    for attacker_dir, matrix_name, _ in PANEL_LAYOUT:
        matrix = load_matrix(attacker_dir, matrix_name)
        alpha_coords, beta_coords = load_coords(attacker_dir, attacker_dir, matrix)
        landscapes.append((matrix, alpha_coords, beta_coords))

    # Use a shared color scale across all subplots for fair visual comparison.
    finite_values = np.concatenate([m[np.isfinite(m)] for m, _, _ in landscapes])
    if finite_values.size == 0:
        raise ValueError("All matrices are NaN; cannot draw heatmaps.")

    vmin = float(np.min(finite_values))
    vmax = float(np.max(finite_values))
    levels = np.linspace(vmin, vmax, 25)

    fig = plt.figure(figsize=(10.8, 11.2), constrained_layout=False)
    grid = fig.add_gridspec(
        3, 2, height_ratios=[1.0, 1.0, 0.1], hspace=0.45, wspace=0.08
    )
    axes_flat = [
        fig.add_subplot(grid[0, 0]),
        fig.add_subplot(grid[0, 1]),
        fig.add_subplot(grid[1, 0]),
        fig.add_subplot(grid[1, 1]),
    ]

    contour = None
    for idx, (_, _, title) in enumerate(PANEL_LAYOUT):
        ax = axes_flat[idx]
        matrix, alpha_coords, beta_coords = landscapes[idx]
        contour = ax.contourf(
            alpha_coords,
            beta_coords,
            matrix.T,
            levels=levels,
            cmap="viridis",
            vmin=vmin,
            vmax=vmax,
        )
        ax.set_title(title, fontsize=25, pad=6)
        ax.set_xlabel(r"$\nabla \mathcal{L}_{\mathrm{safe}}$", fontsize=20, labelpad=6)
        ax.set_ylabel(r"$\nabla \mathcal{L}_{\mathrm{adv}}$", fontsize=20, labelpad=6)
        ax.tick_params(labelsize=13)

        # Keep every panel in a square geometry and positive direction.
        ax.set_box_aspect(1)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(float(np.min(alpha_coords)), float(np.max(alpha_coords)))
        ax.set_ylim(float(np.min(beta_coords)), float(np.max(beta_coords)))

    if contour is None:
        raise RuntimeError("No contour plot was created.")

    cbar_ax = fig.add_subplot(grid[2, :])
    cbar = fig.colorbar(
        contour,
        cax=cbar_ax,
        orientation="horizontal",
    )
    cbar.set_label(r"$\mathcal{L}_{\text{adv}}$", fontsize=30)

    fig.subplots_adjust(left=0.08, right=0.98, top=0.95, bottom=0.08)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PATH, dpi=300)
    plt.close(fig)

    print(f"Saved figure to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
