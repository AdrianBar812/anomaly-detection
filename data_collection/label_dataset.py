"""Combine raw metric CSVs into one labelled dataset.

Labels are inferred from filename pattern `metrics_*_label{0|1}[_tag].csv`.
A `scenario` column is added from the optional trailing tag (defaults to
'normal' or 'anomaly').
"""
from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path

import pandas as pd

LOGGER = logging.getLogger("label_dataset")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_DIR = PROJECT_ROOT / "data_collection" / "dataset" / "raw"
DEFAULT_OUT = PROJECT_ROOT / "data_collection" / "dataset" / "labelled" / "dataset.csv"

FILENAME_RE = re.compile(r"metrics_.*_label(?P<label>[01])(?:_(?P<tag>[A-Za-z0-9\-]+))?\.csv$")


def infer_metadata(path: Path, override_label: int | None) -> tuple[int, str]:
    match = FILENAME_RE.search(path.name)
    if match:
        label = int(match.group("label"))
        tag = match.group("tag")
    else:
        label, tag = None, None

    if override_label is not None:
        label = override_label
    if label is None:
        raise ValueError(
            f"Cannot infer label for {path.name}; rename or pass --label."
        )

    scenario = tag or ("anomaly" if label == 1 else "normal")
    return label, scenario


def combine(raw_dir: Path, out_path: Path, override_label: int | None = None) -> pd.DataFrame:
    csvs = sorted(p for p in raw_dir.glob("*.csv") if p.is_file())
    if not csvs:
        raise FileNotFoundError(f"No CSV files found in {raw_dir}")

    frames = []
    for path in csvs:
        label, scenario = infer_metadata(path, override_label)
        df = pd.read_csv(path)
        df["label"] = label
        df["scenario"] = scenario
        df["source_file"] = path.name
        frames.append(df)
        LOGGER.info("Loaded %s (rows=%d, label=%d, scenario=%s)",
                    path.name, len(df), label, scenario)

    combined = pd.concat(frames, ignore_index=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(out_path, index=False)

    counts = combined["label"].value_counts().sort_index().to_dict()
    scen_counts = combined["scenario"].value_counts().to_dict()
    LOGGER.info("Combined dataset: %d rows -> %s", len(combined), out_path)
    LOGGER.info("Class balance (label): %s", counts)
    LOGGER.info("Scenario distribution: %s", scen_counts)
    return combined


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Combine raw metric CSVs into one labelled dataset.")
    p.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    p.add_argument("--output", type=Path, default=DEFAULT_OUT)
    p.add_argument("--label", type=int, choices=(0, 1), default=None,
                   help="Override label for ALL files (skips filename inference).")
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    combine(args.raw_dir, args.output, args.label)


if __name__ == "__main__":
    main()
