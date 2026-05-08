"""Collect system metrics with psutil and emit 10-second aggregated windows.

Run e.g.:
    python -m data_collection.collect_metrics --duration 600 --label 0
    python -m data_collection.collect_metrics --duration 300 --label 1 --tag cpu_attack
"""
from __future__ import annotations

import argparse
import csv
import logging
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import mean, pstdev
from typing import List

import psutil

LOGGER = logging.getLogger("collect_metrics")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_DIR = PROJECT_ROOT / "data_collection" / "dataset" / "raw"

SAMPLE_INTERVAL_SEC = 1.0
WINDOW_SIZE_SEC = 10

CSV_FIELDS = [
    "timestamp",
    "cpu_mean", "cpu_std", "cpu_max",
    "mem_mean", "mem_std", "mem_max",
    "swap_mean", "proc_count_mean", "proc_count_max",
    "net_bytes_sent", "net_bytes_recv",
    "disk_read_bytes", "disk_write_bytes",
    "label",
]


@dataclass
class Sample:
    cpu: float
    mem_percent: float
    mem_used: float
    swap_percent: float
    proc_count: int
    net_bytes_sent: int
    net_bytes_recv: int
    disk_read_bytes: int
    disk_write_bytes: int


def _safe(call, default):
    try:
        return call()
    except (psutil.Error, OSError, AttributeError) as exc:
        LOGGER.debug("psutil call failed (%s); using default", exc)
        return default


def take_sample() -> Sample:
    return Sample(
        cpu=_safe(lambda: psutil.cpu_percent(interval=None), 0.0),
        mem_percent=_safe(lambda: psutil.virtual_memory().percent, 0.0),
        mem_used=_safe(lambda: float(psutil.virtual_memory().used), 0.0),
        swap_percent=_safe(lambda: psutil.swap_memory().percent, 0.0),
        proc_count=_safe(lambda: len(psutil.pids()), 0),
        net_bytes_sent=_safe(lambda: psutil.net_io_counters().bytes_sent, 0),
        net_bytes_recv=_safe(lambda: psutil.net_io_counters().bytes_recv, 0),
        disk_read_bytes=_safe(lambda: (psutil.disk_io_counters() or _zero()).read_bytes, 0),
        disk_write_bytes=_safe(lambda: (psutil.disk_io_counters() or _zero()).write_bytes, 0),
    )


class _Z:
    read_bytes = 0
    write_bytes = 0


def _zero():
    return _Z()


def aggregate(window: List[Sample], net_start: Sample, disk_start: Sample, label: int) -> dict:
    cpu = [s.cpu for s in window]
    mem = [s.mem_percent for s in window]
    swap = [s.swap_percent for s in window]
    procs = [s.proc_count for s in window]
    last = window[-1]
    return {
        "timestamp": datetime.utcnow().isoformat(timespec="seconds"),
        "cpu_mean": round(mean(cpu), 4),
        "cpu_std": round(pstdev(cpu), 4) if len(cpu) > 1 else 0.0,
        "cpu_max": round(max(cpu), 4),
        "mem_mean": round(mean(mem), 4),
        "mem_std": round(pstdev(mem), 4) if len(mem) > 1 else 0.0,
        "mem_max": round(max(mem), 4),
        "swap_mean": round(mean(swap), 4),
        "proc_count_mean": round(mean(procs), 2),
        "proc_count_max": max(procs),
        "net_bytes_sent": max(0, last.net_bytes_sent - net_start.net_bytes_sent),
        "net_bytes_recv": max(0, last.net_bytes_recv - net_start.net_bytes_recv),
        "disk_read_bytes": max(0, last.disk_read_bytes - disk_start.disk_read_bytes),
        "disk_write_bytes": max(0, last.disk_write_bytes - disk_start.disk_write_bytes),
        "label": label,
    }


def collect(duration_sec: int, label: int, output_dir: Path, tag: str | None = None) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.utcnow().strftime("%Y%m%dT%H%M%S")
    suffix = f"_{tag}" if tag else ""
    out_path = output_dir / f"metrics_{timestamp}_label{label}{suffix}.csv"

    LOGGER.info("Writing metrics to %s", out_path)
    psutil.cpu_percent(interval=None)  # prime cpu_percent

    with out_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        writer.writeheader()

        deadline = time.time() + duration_sec
        window: List[Sample] = []
        window_start_sample = take_sample()
        next_sample_at = time.time()

        while time.time() < deadline:
            sleep_for = next_sample_at - time.time()
            if sleep_for > 0:
                time.sleep(sleep_for)
            sample = take_sample()
            window.append(sample)
            next_sample_at += SAMPLE_INTERVAL_SEC

            if len(window) >= WINDOW_SIZE_SEC:
                row = aggregate(window, window_start_sample, window_start_sample, label)
                writer.writerow(row)
                fh.flush()
                LOGGER.info(
                    "window cpu=%.1f mem=%.1f procs=%s net_tx=%s net_rx=%s",
                    row["cpu_mean"], row["mem_mean"], row["proc_count_max"],
                    row["net_bytes_sent"], row["net_bytes_recv"],
                )
                window = []
                window_start_sample = sample

    LOGGER.info("Done. Wrote %s", out_path)
    return out_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Collect system metrics into a CSV.")
    p.add_argument("--duration", type=int, required=True, help="Total seconds to collect.")
    p.add_argument("--label", type=int, choices=(0, 1), required=True,
                   help="0=normal, 1=anomaly (applied to every window in this run).")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_RAW_DIR,
                   help="Directory to write the CSV into.")
    p.add_argument("--tag", type=str, default=None,
                   help="Optional scenario tag appended to the filename (e.g. cpu_attack).")
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    collect(args.duration, args.label, args.output_dir, args.tag)


if __name__ == "__main__":
    main()
