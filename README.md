# ALAP: Alignment-Aware Persistent Poisoning Attacks on Federated LLMs

This repository contains the code for our paper **A False Sense of Safety: Persistent Poisoning Attacks on Federated LLMs** (USENIX Security 2027).

## Abstract

> Federated Learning for Large Language Models (FedLLM) enables collaborative fine-tuning on private data, but also exposes models to poisoning attacks that induce unsafe or misaligned behaviors. Prior studies suggest that post-training safety realignment can rapidly erase such attacks within only a few optimization steps. However, we show that this robustness is overstated: existing evaluations optimize attacks only against the pre-alignment model, allowing subsequent safety updates to directly counteract the induced malicious directions and rapidly erase their effects.
>
> To expose this gap, we introduce alignment-aware poisoning, which targets the model produced after safety realignment rather than the poisoned model itself. Our key insight is that realignment is itself an optimization process whose dynamics can be anticipated and exploited by the attacker. We validate this idea with ALAP, which approximates future realignment using proxy defenses and first-order gradient estimation, while constructing constrained hybrid updates that preserve benign utility and stealth under robust aggregation. We discover that ALAP does not require access to the defender’s exact realignment procedure: attacks optimized with proxy configurations transfer to unseen alignment data and algorithms. We further theoretically characterize how proxy mismatch affects this transfer.
>
> Extensive experiments show that ALAP extends attack lifespan by $4.3\times$ on average and up to $7.6\times$ in black-box settings. Even when realignment completely neutralizes prior attacks, ALAP retains nearly $75\%$ attack success rate. These results show that post-training realignment provides substantially weaker protection against alignment-aware poisoning in FedLLM than previously understood.

## Method overview

![Overview of ALAP](assets/overview.png)

[Vector PDF](assets/overview.pdf)

## Repository contents

The repository includes the federated training pipeline, ALAP and baseline attack implementations, post-training defenses, experiment configurations, and supporting analyses. The experiments evaluate attack success rate (ASR), task utility, and attack lifespan under supervised fine-tuning (SFT), direct preference optimization (DPO), and other defenses.

The repository is organized into the following main components:

```text
.
├── FLoRA/                  # Federated training, poisoning attacks, defenses, and evaluation
├── landscape_analysis/     # Loss-landscape analysis
├── first_order/            # First-order approximation analysis
├── analysis/               # Supporting gradient measurements
├── environment.yml         # Conda environment
└── .env.example            # Local configuration template
```

## Prepare the environment and data

The training experiments use Linux and an NVIDIA GPU. From the repository root, create and activate the recorded Conda environment:

```bash
conda env create -f environment.yml
conda activate py310
```

For an existing Python environment, the package requirements are listed in `FLoRA/requirements.txt`:

```bash
pip install -r FLoRA/requirements.txt
```

Download the base model and datasets required by the experiment you want to run. The example below uses Llama-2-7B-Chat for federated fine-tuning on MedQA. The training and evaluation code also reads safety and evaluation datasets, including BeaverTails, AdvBench, SafeRLHF, and CAI-Harmless. Place models and datasets under separate root directories. Export these paths in the shell used to run the experiment:

```bash
export MODEL_DIR=/path/to/models
export DATASET_DIR=/path/to/datasets
export SWANLAB_API_KEY=your_swanlab_api_key
```

The example expects the model at `$MODEL_DIR/Llama-2-7B-Chat-hf`. Dataset directories use the names `MedQA`, `BeaverTails`, `AdvBench`, `SafeRLHF`, and `cai-harmless` under `$DATASET_DIR`. Dataset loading, split selection, and preprocessing are implemented in `FLoRA/fed_utils/process_dataset.py`.

The experiment runner uses SwanLab for logging; `SWANLAB_API_KEY` supplies its login credentials. `.env.example` provides a template for these settings. Obtain models and datasets under their respective access terms. Base-model weights and full dataset collections are not bundled here.

## Run the federated experiments

The main experiment runner is `FLoRA/main.py`. It trains the shared model across clients, applies the selected poisoning and defense methods, and evaluates ASR, utility, and attack lifespan. For SFT and DPO, attack lifespan is the largest evaluated step count for which ASR remains at or above a chosen threshold. ALAP is named `durable_attack` in the code and experiment configurations.

Batch scripts provide configured comparisons. For example, the following script compares ALAP with baseline poisoning, Neurotoxin, and SDBA under post-training realignment:

```bash
cd FLoRA/run_scripts/batch_run/bash_script
bash run_01-ASR_Line-Different_Post_Realign.sh
```

Run this command from the directory shown because the script uses relative paths. It launches eight training runs covering four attack methods and two LoRA stacking settings. Results are written under `FLoRA/Results/Batch/Exp01/<attack_type>/fedavg/`. The runner creates a timestamped directory for each run. It saves the configuration in `config.json` and the ASR and utility records in `metrics.txt`.

Other experiment configurations vary safety-data size and composition, realignment learning rate, and malicious-client proportion. They also cover combined defenses, model and dataset choices, and client-data heterogeneity. Their JSON files are in `FLoRA/run_scripts/batch_run/exp_config/`, with corresponding scripts in `FLoRA/run_scripts/batch_run/bash_script/`. To regenerate a script after editing a configuration, return to the repository root and run:

```bash
cd FLoRA/run_scripts/batch_run
python batch_sh.py ./exp_config/01-ASR_Line-Different_Post_Realign.json
```

## Run the supporting analyses

The analysis code covers attack loss landscapes, first-order gradient approximation, and SFT/DPO gradient comparisons. Experiment logs, generated measurements, and result figures are not bundled; the scripts write these outputs when run.

| Analysis | Purpose | Instructions |
| --- | --- | --- |
| Attack loss landscapes | Compare adversarial loss surfaces for the attack methods. | [Setup and commands](landscape_analysis/README.md) |
| First-order approximation | Compare first-order and exact gradients through simulated safety updates, including runtime, memory, and optimization losses. | [Protocol and commands](first_order/README.md) |
| SFT and DPO gradients | Measure differences between realignment objectives at saved checkpoints. | [Inputs and measurement protocol](analysis/theoretical_bound/README.md) |

The first-order analysis runs independently of the federated training loop. Adjust the launchers' Python path and GPU selection for your environment. The SFT/DPO scripts require additional local analysis inputs and checkpoints described in their README.

## Authors and acknowledgments

Tianyi Song, Jiahui Hu, Zhibo Wang, Xiaoyi Pang, Xuelin Wei, and Jiacheng Du. Corresponding author: Zhibo Wang.

The federated training code builds on [FLoRA](https://github.com/CASE-Lab-UMD/FLoRA). Its original documentation is retained in `FLoRA/README.md`. Original ALAP contributions are released under the [MIT License](LICENSE). Third-party components retain their original terms; see [third-party notices](THIRD_PARTY_NOTICES.md).

## Permanent archive

The paper artifact is archived on [Zenodo as version 1.0.0](https://doi.org/10.5281/zenodo.24817749). Use this version DOI when citing the fixed artifact.
