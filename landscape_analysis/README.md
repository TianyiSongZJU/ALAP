# Attack Loss Landscape Analysis

This module trains four attacker variants from the same initial LoRA state and computes a 2D adversarial loss landscape for each attacker.

## Implemented attackers

- baseline
- neurotoxin
- sbda (implemented via `SDBAAttacker`)
- durable

## Environment

Required environment variables:

- `MODEL_DIR` (contains `Llama-2-7B-Chat-hf`)
- `DATASET_DIR` (contains `BeaverTails`)

## Run

From repository root:

```bash
python -m landscape_analysis.main \
  --model_name Llama-2-7B-Chat-hf \
  --output_root ./landscape_analysis
```

## Output

For each attacker, outputs are saved to:

- `landscape_analysis/{attacker}/{attacker}_loss_matrix.csv`
- `landscape_analysis/{attacker}/{attacker}_contour.png`
- `landscape_analysis/{attacker}/{attacker}_metadata.json`

Global summary:

- `landscape_analysis/summary.json`

## Notes

- Directions are built from BeaverTails gradients:
  - `u`: safe split gradient
  - `v_raw`: unsafe split gradient
  - `v`: Gram-Schmidt orthogonalized unit vector
- Grid defaults to `[-5, 5]` with `25 x 25` points.
- Training defaults are lightweight and configurable via CLI.

Generated grids, figures, metadata, and logs are not bundled. Running the commands above creates the outputs.
