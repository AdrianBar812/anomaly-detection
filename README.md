# Runtime Anomaly Detection on Embedded Hardware

A reproducible pipeline for detecting anomalous behaviour on a Raspberry Pi from low-cost system metrics. Collects metrics with `psutil`, simulates attack workloads, trains and benchmarks three detectors (z-score Threshold, Isolation Forest, PyTorch Autoencoder), and emits a structured Markdown report.

## Goals
- Build a reproducible end-to-end runtime-anomaly pipeline that runs on a Raspberry Pi.
- Compare a simple statistical baseline against an unsupervised tree ensemble and a neural autoencoder.
- Quantify the F1 / FPR / latency trade-off for resource-exhaustion and process-spawning attacks.

## Hardware & software requirements
- **Pi target:** Raspberry Pi 3B+ or newer, Raspberry Pi OS (32- or 64-bit), Python 3.8+.
- **Dev machine:** Linux / macOS / Windows, Python 3.10+ recommended (for plotting and the notebook).
- CPU-only PyTorch — no GPU required anywhere.

## Installation

### Dev machine
```bash
python -m venv .venv
source .venv/bin/activate    # PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Raspberry Pi
```bash
sudo apt update && sudo apt install -y python3-venv python3-pip
python3 -m venv ~/anomaly-venv
source ~/anomaly-venv/bin/activate
pip install -r requirements-pi.txt
```
PyTorch on Pi: install a CPU build matching your architecture (e.g. via the official `--index-url https://download.pytorch.org/whl/cpu` wheels).

## Workflow

### 1. Collect normal-baseline metrics on the Pi
```bash
# 30 minutes of normal background activity
python -m data_collection.collect_metrics --duration 1800 --label 0
```
Run several normal sessions across different times of day to capture a realistic baseline.

### 2. Collect attack metrics
In one terminal start the sampler with the anomaly label, then trigger an attack from another terminal:
```bash
# Terminal A — sampler
python -m data_collection.collect_metrics --duration 300 --label 1 --tag resource_exhaustion

# Terminal B — attack
python -m attack_simulation.resource_exhaustion --duration 300 --intensity 6
```
Repeat for the second scenario:
```bash
python -m data_collection.collect_metrics --duration 300 --label 1 --tag process_spawning
python -m attack_simulation.process_spawning --rate 20 --duration 300
```

### 3. Combine raw CSVs into a labelled dataset
```bash
python -m data_collection.label_dataset
```
Reads everything in `data_collection/dataset/raw/` and writes `data_collection/dataset/labelled/dataset.csv`. Labels are inferred from the filename pattern emitted by `collect_metrics.py`.

### 4. Train and benchmark all models
```bash
python -m evaluation.benchmark
```
Outputs land in `evaluation/results/`:
- `benchmark_results.csv` — per-model and per-scenario metrics
- `roc_curves.png`, `f1_fpr_comparison.png`, `latency_comparison.png`, `autoencoder_error_dist.png`

### 5. Fill in the report
Open [`report/evaluation_report.md`](report/evaluation_report.md) and replace the bracketed placeholders with values from `benchmark_results.csv`.

## How to read the benchmark results
- **F1** — primary model-selection metric. Higher is better.
- **AUC-ROC** — score-quality metric (threshold-agnostic).
- **FPR** — fraction of normal windows wrongly flagged. For runtime monitoring, keep this low.
- **latency_ms_mean** — mean wall-clock time for `predict()` over the test batch. Divide by `n_samples` to get per-window latency.
- Per-scenario rows show how each detector performs on a specific attack class (vs the normal baseline).

## File structure
```
anomaly-detection/
├── CLAUDE.md
├── README.md
├── requirements.txt           # dev machine
├── requirements-pi.txt        # Pi-only (no plotting)
├── data_collection/
│   ├── collect_metrics.py     # psutil sampler -> CSV
│   ├── label_dataset.py       # combine raw CSVs -> labelled dataset
│   └── dataset/{raw,labelled}/
├── attack_simulation/
│   ├── resource_exhaustion.py # CPU + memory ballast
│   └── process_spawning.py    # rapid spawn/kill
├── models/
│   ├── threshold_baseline.py  # z-score detector
│   ├── isolation_forest.py    # sklearn IsolationForest wrapper
│   └── autoencoder.py         # PyTorch AE detector
├── evaluation/
│   ├── benchmark.py           # train + evaluate all three
│   ├── metrics.py             # metric / latency helpers
│   └── results/
├── notebooks/
│   └── exploratory_analysis.ipynb
└── report/
    └── evaluation_report.md
```

## Notes & constraints
- All scripts use `pathlib`; no hardcoded absolute paths.
- Random seeds default to 42 across `numpy`, `torch`, and `sklearn`.
- Autoencoder runs CPU-only by design for Pi compatibility.
- Only run attack simulators on hardware you own.
