"""Resource exhaustion attack simulator: CPU burn + memory ballooning.

Use only on hardware you own. Run for short, bounded durations.

Example:
    python -m attack_simulation.resource_exhaustion --duration 60 --intensity 5
"""
from __future__ import annotations

import argparse
import logging
import os
import threading
import time
from datetime import datetime

LOGGER = logging.getLogger("resource_exhaustion")

_stop_event = threading.Event()


def _cpu_burn() -> None:
    while not _stop_event.is_set():
        # tight loop; periodic check keeps it interruptible
        for _ in range(10_000):
            pass


def run(duration_sec: int, intensity: int) -> None:
    intensity = max(1, min(10, intensity))
    cpu_threads = max(1, (os.cpu_count() or 1) * intensity // 5)  # 1..2x cores
    mem_mb_per_intensity = 64
    target_mb = mem_mb_per_intensity * intensity

    LOGGER.info("[%s] START resource_exhaustion duration=%ds intensity=%d "
                "cpu_threads=%d target_mem_MB=%d",
                datetime.utcnow().isoformat(timespec="seconds"),
                duration_sec, intensity, cpu_threads, target_mb)

    threads = [threading.Thread(target=_cpu_burn, daemon=True) for _ in range(cpu_threads)]
    for t in threads:
        t.start()

    ballast: list[bytearray] = []
    try:
        # Allocate memory in 32 MB chunks until we hit target.
        chunk = 32 * 1024 * 1024
        allocated = 0
        while allocated < target_mb * 1024 * 1024:
            try:
                ballast.append(bytearray(chunk))
                allocated += chunk
            except MemoryError:
                LOGGER.warning("MemoryError at %d MB; stopping allocation", allocated // (1024 * 1024))
                break

        LOGGER.info("Allocated ~%d MB of memory ballast", allocated // (1024 * 1024))
        time.sleep(duration_sec)
    finally:
        _stop_event.set()
        for t in threads:
            t.join(timeout=2)
        ballast.clear()
        LOGGER.info("[%s] STOP resource_exhaustion",
                    datetime.utcnow().isoformat(timespec="seconds"))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Simulate CPU + memory exhaustion.")
    p.add_argument("--duration", type=int, required=True)
    p.add_argument("--intensity", type=int, default=5, choices=range(1, 11), metavar="[1-10]")
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    run(args.duration, args.intensity)


if __name__ == "__main__":
    main()
