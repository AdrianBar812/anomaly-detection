# Runtime Anomaly Detection — Evaluation Report

> Fill in the bracketed `<…>` placeholders after running `python -m evaluation.benchmark`.

## 1. Executive Summary
This report compares three runtime anomaly detectors — a z-score Threshold baseline, an Isolation Forest, and a PyTorch Autoencoder — for detecting attack-like behaviour on a Raspberry Pi from low-cost system metrics (CPU, memory, swap, process count, network, disk I/O).

**Headline result:** `<best model>` achieves the best F1 (`<value>`) at an FPR of `<value>` with mean inference latency of `<value> ms`.

## 2. Methodology

### 2.1 Data Collection Setup
- **Hardware:** Raspberry Pi `<model, RAM>`, OS `<Raspberry Pi OS version>`.
- **Sampler:** [`data_collection/collect_metrics.py`](../data_collection/collect_metrics.py) using `psutil`, sampling every 1 s and emitting one row per 10 s window (mean / std / max per metric).
- **Total recorded:** `<X minutes normal>` + `<Y minutes attack>` across `<N>` sessions.

### 2.2 Feature Engineering
Per 10 s window:
- `cpu_mean`, `cpu_std`, `cpu_max`
- `mem_mean`, `mem_std`, `mem_max`, `swap_mean`
- `proc_count_mean`, `proc_count_max`
- `net_bytes_sent`, `net_bytes_recv` (delta over the window)
- `disk_read_bytes`, `disk_write_bytes` (delta over the window)

Features are standardised with a `StandardScaler` fitted only on training-set normals.

### 2.3 Attack Scenarios
| Scenario | Script | Description |
|---|---|---|
| Resource exhaustion | [`attack_simulation/resource_exhaustion.py`](../attack_simulation/resource_exhaustion.py) | CPU-burning threads + bytearray memory ballast |
| Process spawning   | [`attack_simulation/process_spawning.py`](../attack_simulation/process_spawning.py) | Rapid spawn/kill of short-lived subprocesses |

### 2.4 Evaluation Protocol
- **Split:** 80 % train / 10 % validation / 10 % test (stratified). Unsupervised models train on **normal samples only**.
- **Metrics:** accuracy, precision, recall, F1, AUC-ROC, FPR. Latency measured as mean ± std over 50 calls of `predict(test_set)`.
- **Tuning:** Threshold k swept on val; Autoencoder threshold swept on val; Isolation Forest grid search optional.

## 3. Model Descriptions

### 3.1 Threshold Baseline
For each feature, compute mean μ and std σ on training normals. A sample is flagged if **any** feature has |z| > k (default k = 3, tuned on val by F1). Anomaly score = max |z|.

### 3.2 Isolation Forest
Wrapper around `sklearn.ensemble.IsolationForest` (default `n_estimators=100`, `contamination='auto'`). Score = negated `decision_function` (higher = more anomalous).

### 3.3 Autoencoder
PyTorch MLP autoencoder, architecture `input → 32 → 16 → 8 → 16 → 32 → input`, ReLU hidden activations. Trained on normals only with MSE loss, Adam (lr=1e-3), 100 epochs, batch size 32. Anomaly score = per-sample reconstruction MSE; threshold tuned on val.

## 4. Results

### 4.1 Overall Performance Table
| Model | Accuracy | Precision | Recall | F1 | AUC-ROC | FPR | Latency (ms) |
|---|---|---|---|---|---|---|---|
| Threshold        | `<>` | `<>` | `<>` | `<>` | `<>` | `<>` | `<>` |
| Isolation Forest | `<>` | `<>` | `<>` | `<>` | `<>` | `<>` | `<>` |
| Autoencoder      | `<>` | `<>` | `<>` | `<>` | `<>` | `<>` | `<>` |

ROC curves: ![ROC](../evaluation/results/roc_curves.png)

F1 vs FPR: ![F1 vs FPR](../evaluation/results/f1_fpr_comparison.png)

### 4.2 Per-Scenario Analysis
| Scenario | Model | Precision | Recall | F1 |
|---|---|---|---|---|
| resource_exhaustion | Threshold        | `<>` | `<>` | `<>` |
| resource_exhaustion | Isolation Forest | `<>` | `<>` | `<>` |
| resource_exhaustion | Autoencoder      | `<>` | `<>` | `<>` |
| process_spawning    | Threshold        | `<>` | `<>` | `<>` |
| process_spawning    | Isolation Forest | `<>` | `<>` | `<>` |
| process_spawning    | Autoencoder      | `<>` | `<>` | `<>` |

### 4.3 Latency Analysis
Latency comparison: ![Latency](../evaluation/results/latency_comparison.png)

Autoencoder reconstruction error distribution: ![AE error dist](../evaluation/results/autoencoder_error_dist.png)

## 5. Discussion

### 5.1 Detection Accuracy vs False Positive Trade-off
`<Discuss the operating points: which model offers the best F1, which is most aggressive, which trips false alarms.>`

### 5.2 Suitability for Constrained Environments
`<Compare model size, training cost, inference latency, and memory footprint on the Pi. Note CPU-only PyTorch performance.>`

### 5.3 Limitations
- Dataset collected on a single Pi over `<N>` hours — limited diversity of "normal" workloads.
- Attack simulators are coarse approximations; real attacks may look different.
- Window size (10 s) trades latency for stability.

## 6. Recommendation
`<Recommend the model best suited for deployment, with a one-paragraph justification grounded in the numbers above.>`

## 7. Appendix — Hyperparameters & Configuration

| Component | Setting | Value |
|---|---|---|
| Sampler | sample interval | 1 s |
| Sampler | window size     | 10 s |
| Threshold | k (tuned)     | `<>` |
| Isolation Forest | n_estimators | 100 |
| Isolation Forest | contamination | auto |
| Autoencoder | architecture | input → 32 → 16 → 8 → 16 → 32 → input |
| Autoencoder | epochs       | 100 |
| Autoencoder | batch size   | 32 |
| Autoencoder | learning rate | 1e-3 |
| Autoencoder | threshold (tuned) | `<>` |
| Random seed | numpy / torch / sklearn | 42 |
