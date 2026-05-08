"""End-to-end benchmark: train + evaluate all three detectors.

Run:
    python -m evaluation.benchmark

Outputs:
    evaluation/results/benchmark_results.csv
    evaluation/results/roc_curves.png
    evaluation/results/f1_fpr_comparison.png
    evaluation/results/latency_comparison.png
    evaluation/results/autoencoder_error_dist.png
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from evaluation.metrics import compute_metrics, latency_benchmark
from models.autoencoder import AutoencoderDetector
from models.isolation_forest import IsolationForestDetector
from models.threshold_baseline import ThresholdDetector

LOGGER = logging.getLogger("benchmark")
SEED = 42

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = PROJECT_ROOT / "data_collection" / "dataset" / "labelled" / "dataset.csv"
RESULTS_DIR = PROJECT_ROOT / "evaluation" / "results"

NON_FEATURE_COLS = {"timestamp", "label", "scenario", "source_file"}


def load_dataset(path: Path) -> tuple[pd.DataFrame, pd.Series, pd.Series | None]:
    df = pd.read_csv(path)
    if "label" not in df.columns:
        raise ValueError(f"Dataset {path} missing 'label' column.")
    feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]
    X = df[feature_cols].astype(float)
    y = df["label"].astype(int)
    scenario = df["scenario"] if "scenario" in df.columns else None
    LOGGER.info("Loaded %d rows, %d features, classes=%s",
                len(df), len(feature_cols), y.value_counts().to_dict())
    return X, y, scenario


def _split(X, y, scenario):
    """80/10/10 train (normal-only) / val / test, preserving label balance in val+test."""
    idx = np.arange(len(X))
    train_idx, holdout_idx = train_test_split(
        idx, test_size=0.20, random_state=SEED, stratify=y,
    )
    val_idx, test_idx = train_test_split(
        holdout_idx, test_size=0.50, random_state=SEED, stratify=y.iloc[holdout_idx],
    )
    # Restrict training set to normal samples only.
    train_normal_idx = train_idx[y.iloc[train_idx].to_numpy() == 0]
    LOGGER.info("Splits: train_normal=%d val=%d test=%d",
                len(train_normal_idx), len(val_idx), len(test_idx))
    return train_normal_idx, val_idx, test_idx


def _evaluate_one(name, predict_fn, score_fn, X, y) -> dict:
    y_pred = predict_fn(X)
    y_score = score_fn(X)
    m = compute_metrics(y, y_pred, y_score)
    lat = latency_benchmark(predict_fn, X, n_runs=50)
    m.update(lat)
    m["model"] = name
    return m, y_score


def _plot_roc(roc_data: dict[str, tuple[np.ndarray, np.ndarray]], out: Path) -> None:
    plt.figure(figsize=(6, 5))
    for name, (y_true, y_score) in roc_data.items():
        if len(np.unique(y_true)) < 2:
            continue
        fpr, tpr, _ = roc_curve(y_true, y_score)
        plt.plot(fpr, tpr, label=name)
    plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("ROC curves")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()


def _plot_f1_fpr(results: pd.DataFrame, out: Path) -> None:
    overall = results[results["scenario"] == "overall"]
    if overall.empty:
        return
    x = np.arange(len(overall))
    width = 0.35
    plt.figure(figsize=(7, 4.5))
    plt.bar(x - width / 2, overall["f1"], width, label="F1")
    plt.bar(x + width / 2, overall["false_positive_rate"], width, label="FPR")
    plt.xticks(x, overall["model"])
    plt.ylabel("Score")
    plt.title("F1 vs False Positive Rate")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()


def _plot_latency(results: pd.DataFrame, out: Path) -> None:
    overall = results[results["scenario"] == "overall"]
    if overall.empty:
        return
    plt.figure(figsize=(6, 4))
    plt.bar(overall["model"], overall["latency_ms_mean"],
            yerr=overall["latency_ms_std"], capsize=4)
    plt.ylabel("Latency per batch (ms)")
    plt.title("Inference latency comparison")
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()


def _plot_ae_error_dist(scores: np.ndarray, y: np.ndarray, threshold: float | None, out: Path) -> None:
    plt.figure(figsize=(6, 4))
    plt.hist(scores[y == 0], bins=40, alpha=0.6, label="normal")
    if (y == 1).any():
        plt.hist(scores[y == 1], bins=40, alpha=0.6, label="anomaly")
    if threshold is not None:
        plt.axvline(threshold, color="k", linestyle="--", label=f"threshold={threshold:.4f}")
    plt.xlabel("Reconstruction error (MSE)")
    plt.ylabel("Count")
    plt.title("Autoencoder reconstruction error distribution")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()


def run(dataset_path: Path, results_dir: Path, ae_epochs: int) -> pd.DataFrame:
    results_dir.mkdir(parents=True, exist_ok=True)
    X, y, scenario = load_dataset(dataset_path)
    train_idx, val_idx, test_idx = _split(X, y, scenario)

    scaler = StandardScaler().fit(X.iloc[train_idx])
    X_train = scaler.transform(X.iloc[train_idx])
    X_val = scaler.transform(X.iloc[val_idx])
    X_test = scaler.transform(X.iloc[test_idx])
    y_val = y.iloc[val_idx].to_numpy()
    y_test = y.iloc[test_idx].to_numpy()

    # ---- Threshold baseline
    thr = ThresholdDetector(k=3.0).fit(X_train)
    thr.tune_threshold(X_val, y_val)

    # ---- Isolation Forest
    iso = IsolationForestDetector(n_estimators=100, contamination="auto").fit(X_train)

    # ---- Autoencoder
    ae = AutoencoderDetector(input_dim=X_train.shape[1])
    ae.fit(X_train, epochs=ae_epochs, lr=1e-3, batch_size=32, verbose=True)
    ae.find_threshold(X_val, y_val)

    detectors = {
        "Threshold": (thr.predict, thr.score),
        "IsolationForest": (iso.predict, iso.score),
        "Autoencoder": (ae.predict, ae.score),
    }

    rows = []
    roc_data: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    ae_test_scores = None

    for name, (predict_fn, score_fn) in detectors.items():
        m, y_score = _evaluate_one(name, predict_fn, score_fn, X_test, y_test)
        m["scenario"] = "overall"
        rows.append(m)
        roc_data[name] = (y_test, y_score)
        if name == "Autoencoder":
            ae_test_scores = y_score

    # Per-scenario evaluation (if scenario column exists)
    if scenario is not None:
        scen_test = scenario.iloc[test_idx].to_numpy()
        for scen in sorted(set(scen_test)):
            if scen == "normal":
                continue
            mask_anom = scen_test == scen
            mask_norm = scen_test == "normal"
            mask = mask_anom | mask_norm
            if mask.sum() < 5 or len(set(y_test[mask])) < 2:
                continue
            for name, (predict_fn, score_fn) in detectors.items():
                X_sub = X_test[mask]
                y_sub = y_test[mask]
                preds = predict_fn(X_sub)
                scores = score_fn(X_sub)
                m = compute_metrics(y_sub, preds, scores)
                m["latency_ms_mean"] = float("nan")
                m["latency_ms_std"] = float("nan")
                m["n_samples"] = int(mask.sum())
                m["n_runs"] = 0
                m["model"] = name
                m["scenario"] = scen
                rows.append(m)

    results = pd.DataFrame(rows)
    cols = ["scenario", "model", "accuracy", "precision", "recall", "f1",
            "auc_roc", "false_positive_rate", "latency_ms_mean", "latency_ms_std",
            "n_samples", "n_runs"]
    results = results[[c for c in cols if c in results.columns]]
    out_csv = results_dir / "benchmark_results.csv"
    results.to_csv(out_csv, index=False)
    LOGGER.info("Saved results to %s", out_csv)

    _plot_roc(roc_data, results_dir / "roc_curves.png")
    _plot_f1_fpr(results, results_dir / "f1_fpr_comparison.png")
    _plot_latency(results, results_dir / "latency_comparison.png")
    if ae_test_scores is not None:
        _plot_ae_error_dist(ae_test_scores, y_test, ae.threshold,
                            results_dir / "autoencoder_error_dist.png")

    return results


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Benchmark all anomaly detectors.")
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    p.add_argument("--ae-epochs", type=int, default=100)
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    run(args.dataset, args.results_dir, args.ae_epochs)


if __name__ == "__main__":
    main()
