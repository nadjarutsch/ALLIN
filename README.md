# ALLIN: Assigning Losses to Latent Interventions

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Official codebase for the MSc Artificial Intelligence thesis:

> **Joint Intervention Detection and Causal Discovery**  
> Nadja Rutsch — Informatics Institute (IvI) & QUVA Deep Vision Lab, University of Amsterdam (2023)  
> Supervised by Phillip Lippe and Dr. Sara Magliacane  
> 📄 [Read the thesis (PDF)](docs/RutschN_Joint_Intervention_Detection_and_Causal_Discovery.pdf)

---

## Overview

Most interventional causal discovery methods assume that a dataset is already split into labeled observational and interventional batches. This project studies the **latent intervention** setting, where samples from an observational Structural Causal Model (SCM) and unknown perfect single-target interventions are mixed together without labels.

The repository implements and benchmarks two approaches on synthetic linear Gaussian SCMs:

1. **ALLIN (*Assigning Losses to Latent INterventions*)** — a differentiable causal discovery method building on NOTEARS that alternates between:
   - estimating soft datapoint-to-regime assignments $p(x_m) \in (0, 1)^D$ with a neural assignment model (an MLP, or a linear layer on cluster memberships), and
   - fitting the observational SCM ($W_{\text{obs}}, b_{\text{obs}}$) and interventional biases ($b_{\text{int}}$) under the continuous acyclicity constraint $h(W_{\text{obs}}) = 0$.
2. **PC-JCI with clustering** — a sequential baseline that first separates mixed datapoints via clustering (GMM or $k$-means) and then encodes cluster memberships as context variables in the Joint Causal Inference (JCI) framework with the PC algorithm.

Both methods are compared against **NOTEARS**, **PC**, **DCDI-L** (Faria et al., 2022), **ENCO** (Lippe et al., 2022), and oracle baselines.

---

## Installation

Python 3.10–3.12 is recommended. Create a virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Or with [`uv`](https://docs.astral.sh/uv/):

```bash
uv venv && source .venv/bin/activate
uv pip install -r requirements.txt
```

> **Note:** Experiments log metrics and graph plots to [Weights & Biases](https://wandb.ai/) by default. To run locally without a W&B account, prefix any command with `WANDB_MODE=disabled` (or `WANDB_MODE=offline`).

---

## Quickstart

Configurations are managed with [Hydra](https://hydra.cc/) (`src/config/`). By default, `config.yaml` evaluates 50 random seeds (`start_seed=0`, `end_seed=50`) on 10-variable Erdős–Rényi DAGs with expected neighborhood size $\mathbb{E}[N] = 4$.

Run a quick **1-seed smoke test** of ALLIN (MSE) without W&B:

```bash
WANDB_MODE=disabled python src/main.py \
  causal_discovery=idiod \
  causal_discovery.model.max_steps=8 \
  start_seed=0 end_seed=1
```

Hydra saves per-run logs, graph plots, and estimated weight matrices into `outputs/<date>/<time>/`.

---

## Running Methods & Baselines

Override `causal_discovery` and `clustering` via Hydra CLI flags:

| Thesis Method | Command (example for 1 seed) |
|---|---|
| **ALLIN (MSE)** *(main method)* | `WANDB_MODE=disabled python src/main.py causal_discovery=idiod causal_discovery.model.max_steps=8 start_seed=0 end_seed=1` |
| **ALLIN Gaussian (NLL)** | `WANDB_MODE=disabled python src/main.py causal_discovery=allin causal_discovery.model.max_steps=8 start_seed=0 end_seed=1` |
| **ALLIN GMM** | `WANDB_MODE=disabled python src/main.py causal_discovery=idiod_context clustering=gmm start_seed=0 end_seed=1` |
| **ALLIN $Z$-oracle** *(known targets)* | `WANDB_MODE=disabled python src/main.py causal_discovery=idiod_target clustering=target start_seed=0 end_seed=1` |
| **PC-JCI GMM** | `WANDB_MODE=disabled python src/main.py causal_discovery=pc_causallearn clustering=gmm start_seed=0 end_seed=1` |
| **PC-JCI $k$-means** | `WANDB_MODE=disabled python src/main.py causal_discovery=pc_causallearn clustering=kmeans start_seed=0 end_seed=1` |
| **PC** *(baseline)* | `WANDB_MODE=disabled python src/main.py causal_discovery=pc_causallearn clustering=none start_seed=0 end_seed=1` |
| **NOTEARS** *(baseline)* | `WANDB_MODE=disabled python src/main.py causal_discovery=notears causal_discovery.model.lambda1=0.22 causal_discovery.model.w_threshold=0.03 start_seed=0 end_seed=1` |
| **ENCO** *(known targets reference)* | `WANDB_MODE=disabled python src/main.py causal_discovery=enco start_seed=0 end_seed=1` |
| **DCDI-L** *(Faria et al., 2022)* | `WANDB_MODE=disabled python src/main.py causal_discovery=faria start_seed=0 end_seed=1` |

### Common Experiment Overrides

- **Graph density** ($\mathbb{E}[N] \in \{2, 3, 4\}$): `graph.e_n=2` (in the thesis, optimal ALLIN iterations are `max_steps=2` for $\mathbb{E}[N]=2$, `7` for $\mathbb{E}[N]=3$, and `8` for $\mathbb{E}[N]=4$).
- **Dataset size** (thesis main setting uses $M = 22{,}000$, default config uses $M = 5{,}000$): `dist.n=22000`.
- **Number of intervened variables** ($R \in \{0, 2, \dots, 10\}$): `n_intv_targets=4`.
- **Interventional mean shift**: `dist.intv_mean=0.0`.
- **Multimodal observational SCM**: `dist.obs_means=[-1,1]`.
- **W&B logging**: set `wandb.entity=<your-entity>` and `wandb.project=<your-project>` after running `wandb login`.

---

## Repository Structure & Naming Map

> **Naming note:** During development, ALLIN went by the working acronym `IDIOD` (see the thesis acknowledgements). Those internal names are preserved in the code and Hydra configs:
> - `idiod` (`src/causal_discovery/idiod/`, `causal_discovery=idiod`) → **ALLIN (MSE)** in the thesis
> - `allin` (`src/causal_discovery/allin/`, `causal_discovery=allin`) → **ALLIN Gaussian (NLL)** in the thesis
> - `faria` (`src/causal_discovery/faria/`, `causal_discovery=faria`) → **DCDI-L** (Faria et al., 2022)

```text
ALLIN/
├── docs/
│   └── RutschN_Joint_Intervention_Detection_and_Causal_Discovery.pdf
├── notebooks/
│   └── ALLIN_prototype.ipynb       # Early chain-graph prototype notebook
├── src/
│   ├── main.py                     # Main Hydra experiment entry point
│   ├── sweep.py                    # Optuna hyperparameter sweep runner
│   ├── metrics.py                  # SHD, FP, FN, undirected edge metrics
│   ├── plotting.py                 # Graph visualization & W&B image logging
│   ├── utils.py                    # Seeding and device utilities
│   ├── config/                     # Hydra configs (main, methods, clusterers, sweeps)
│   ├── clustering/                 # GMM, k-means, oracle, and no-op clusterers
│   ├── data_generation/            # Linear Gaussian DAG & interventional data generation
│   └── causal_discovery/
│       ├── idiod/                  # ALLIN (MSE) model & MLP/identity mixture modules
│       ├── allin/                  # ALLIN Gaussian (NLL) model & mixture modules
│       ├── notears/                # Adapted NOTEARS + ALLIN augmented-Lagrangian solver
│       ├── pc/                     # Adapted causal-learn PC algorithm
│       ├── enco/                   # Vendored ENCO baseline
│       └── faria/                  # Vendored DCDI-L baseline (excluded from license)
├── requirements.txt
├── LICENSE
└── THIRD_PARTY_NOTICES.md
```

---

## Citation

If you find this code or thesis useful in your work, please cite:

```bibtex
@mastersthesis{rutsch2023allin,
  title  = {Joint Intervention Detection and Causal Discovery},
  author = {Rutsch, Nadja},
  year   = {2023},
  month  = feb,
  school = {University of Amsterdam},
  type   = {MSc Thesis}
}
```

---

## License & Third-Party Code

Original code in this repository is licensed under the **Apache License, Version 2.0** — see [`LICENSE`](LICENSE).

This repository also includes or adapts third-party baselines and graph utilities (**NOTEARS**, **ENCO**, **causal-learn**, **DCDI**, and **DCDI-L**). Note in particular that `src/causal_discovery/faria/` and the thesis PDF in `docs/` are **excluded** from the Apache-2.0 license. See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for full attributions, upstream licenses, and modification notices.
