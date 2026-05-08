"""Abnormal process-spawning simulator.

Repeatedly spawns and kills short-lived subprocesses to mimic fork-bomb-like
behaviour without exhausting the system. Use only on hardware you own.

Example:
    python -m attack_simulation.process_spawning --rate 20 --duration 60
"""
from __future__ import annotations

import argparse
import logging
import subprocess
import sys
import time
from datetime import datetime

LOGGER = logging.getLogger("process_spawning")

SHORT_NOOP = [sys.executable, "-c", "import time; time.sleep(0.05)"]


def _now() -> str:
    return datetime.utcnow().isoformat(timespec="milliseconds")


def run(rate_per_sec: int, duration_sec: int) -> None:
    rate_per_sec = max(1, rate_per_sec)
    interval = 1.0 / rate_per_sec
    deadline = time.time() + duration_sec
    spawned = 0

    LOGGER.info("[%s] START process_spawning rate=%d/s duration=%ds", _now(), rate_per_sec, duration_sec)

    try:
        while time.time() < deadline:
            t_start = time.time()
            try:
                proc = subprocess.Popen(
                    SHORT_NOOP,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                spawned += 1
                LOGGER.debug("[%s] spawn pid=%s", _now(), proc.pid)
                # Give it a hair to start, then kill.
                time.sleep(min(0.01, interval / 2))
                proc.kill()
                LOGGER.debug("[%s] kill  pid=%s", _now(), proc.pid)
            except OSError as exc:
                LOGGER.warning("spawn failed: %s", exc)

            elapsed = time.time() - t_start
            remaining = interval - elapsed
            if remaining > 0:
                time.sleep(remaining)
    finally:
        LOGGER.info("[%s] STOP process_spawning total_spawned=%d", _now(), spawned)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Simulate abnormal process spawning.")
    p.add_argument("--rate", type=int, required=True, help="Processes per second (>=1).")
    p.add_argument("--duration", type=int, required=True, help="Seconds to run.")
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    run(args.rate, args.duration)


if __name__ == "__main__":
    main()
