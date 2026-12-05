# First-order gradient diagnostics

This initial-checkpoint experiment compares standard FO (`create_graph=False`), matched FO (each one-step graph is immediately detached), and exact differentiation. The methods share initialization and batches, use FP32 and checkpointing, and evaluate seeds 42/123/3407 with K=2/4/8. Each timing uses three repeats after warmup. It does not repeat the 20-step outer optimization experiment.

## Run

Prepare the model and environment as described in [README.md](README.md). Adjust the Python path and GPU selection in the launcher, then run from the repository root:

```bash
conda activate py310
bash first_order/run_followup.sh
```

Optional output directories can be supplied:

```bash
bash first_order/run_followup.sh first_order/followup_reproduction_runs first_order/followup_reproduction_results
```

The default run and summary directories are `first_order/followup_runs/` and `first_order/followup_results/`. They are generated at runtime and are not bundled.

## Measurements

The scripts compare gradient fidelity, endpoints, runtime, and memory across the three implementations. For seed 42, additional diagnostics vary the inner learning rate, inspect LoRA A/B gradient blocks, and compare unrolled exact differentiation with reverse replay using Hessian-vector products.

Interpret cosine similarity together with relative L2 error and block-level measurements: a high whole-vector cosine can hide discrepancies in small-norm parameter blocks. The enlarged-learning-rate settings are diagnostic controls. These local SGD measurements do not establish accuracy for longer realignment or other optimizers.
