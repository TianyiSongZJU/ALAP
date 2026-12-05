# SFT and DPO gradient measurements

These scripts compare SFT and DPO gradients at the same LoRA parameter point using shared chosen-response tokens. They report gradient norms, absolute and relative differences, and cosine similarity. The protocol uses FP32, disables dropout, and averages gradients over 16 SafeRLHF validation pairs. DPO uses beta=0.1 with an adapter-disabled base-model reference.

## Required inputs

The scripts expect local SFT/DPO checkpoint trajectories, validation data, and analysis manifests under `analysis/smoothness/single_dataset_experiments/saferlhf/`. They also import `make_trainer` from the local `analysis/smoothness/empirical_smoothness.py` helper. These additional inputs, helper, and model checkpoints are not bundled; adapt the paths and trainer integration to your local realignment setup before running.

## Run order

From the repository root, with the training environment active:

```bash
python analysis/theoretical_bound/test_gradient_gap.py
python analysis/theoretical_bound/measure_gradient_gap.py --gpu 2
python analysis/theoretical_bound/measure_gradient_ablations.py --gpu 2
```

The first measurement generates `gradient_gap_results/`. The ablation script reads its metadata and measurements, so run it afterward; it generates `gradient_ablations_results/`. Select an available GPU using `--gpu`. Both scripts accept `--output`; the ablation script currently reads the first measurement from its default directory.

## Objectives and interpretation

The main comparison reports both sequence-mean SFT and global token-mean SFT. DPO averages sequence preference losses over pairs. The ablations additionally compare per-sequence token normalization and a unit-weight linear log-ratio surrogate; the latter is not standard DPO.

Measurements are restricted to the supplied LoRA checkpoints. They do not provide a uniform theoretical gradient bound or establish a causal relationship with attack lifespan. Generated reports, calibration records, CSV measurements, and previous run outputs are not included in this code release.
