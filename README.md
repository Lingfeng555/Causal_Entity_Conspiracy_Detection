# Causal Graphs in Conspiracy Detection

This repository contains code for classifying conspiracy-related texts using **CEFG** (a causal/entity-centric hypergraph model) and for estimating **causal contributions of nodes** with **HyperSCI**.

The repo includes:

* **CEFG training / evaluation** (document-level conspiracy classification)
* **Hyperparameter search** via Optuna
* **Causal contribution learning** (HyperSCI over CEFG hypergraphs)
* Small scripts to reproduce common experiments and plots

## Quickstart

### 1) Install dependencies

Create and activate a virtual environment (recommended), then install requirements.

```bash
pip install -r requirements.txt
```

### 2) Reproduce the baseline result (CEFG)

Runs a short CEFG training pipeline on the default dataset.

```bash
python3 test_train.py
```

### 3) Hyperparameter search (Optuna)

Runs the Optuna-based optimizer defined in `main.py`.

```bash
python3 main.py
```

### 4) Train the causal model (HyperSCI)

Trains HyperSCI to estimate node-level causal contributions using Leave-One-Out counterfactual ground truth.

```bash
python3 train_causal.py
```

### 5) Run experiments

Two convenience scripts are included:

* Minimal “nodes needed” experiment:

```bash
python3 run_experiment.py
```

* “True causal” experiment (end-to-end causal contribution evaluation):

```bash
python3 run_true_causal_experiment.py
```

## Data layout

Datasets live under `data/`:

* `data/dataset_en_train.json`, `data/dataset_en_test.json`
* `data/dataset_es_train.json`, `data/dataset_es_test.json`
* `data/dataset_*_official_test_nolabels.json` (for official test submissions)

The project code loads splits via `src/dataset.py` (see `TextDataset`).

## Checkpoints / outputs

Common locations used by the scripts:

* Pretrained / best checkpoints: `models/`
	* `models/best_model.pt`
	* `models/finetuned_bert/best_model.pt`
* Training outputs / checkpoints: `checkpoints/`
	* `test_train.py` saves to `checkpoints/causal/model.pt`
* Experiment results: `results/` (created by scripts like `run_experiment.py`)

If you’re running from scratch, create these folders as needed.

## Plot/demo utility

`bplot_conspiracies.py` is a small plotting/demo script that classifies a list of texts and writes a bar plot to `conspiracy_classification.png`.

## Notes & troubleshooting

* **GPU vs CPU**: scripts select CUDA automatically if available (`torch.cuda.is_available()`). Some defaults are tuned for GPU; reduce batch sizes if you hit OOM.
* **Long dependency list**: `requirements.txt` is a full environment freeze. If installation is slow or fails, consider using a clean venv and reinstalling, or trimming the requirements to the minimal set needed for your run.
* **Missing `test_causal.py`**: older instructions referenced `test_causal.py`, but in this branch the causal training entry point is `train_causal.py`.

## Repository structure (high level)

* `src/cefg/cefg.py`: CEFG model
* `src/models/`: model components (hypergraph classifier, embedder, HyperSCI wrapper)
* `src/Training_pipeline.py`: training loop
* `src/dataset.py`: dataset utilities

## Citing / attribution

If you use this code in research, please cite the associated paper/project (add citation details here if/when available).