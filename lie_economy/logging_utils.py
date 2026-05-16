from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from time import strftime
from typing import Iterable


def create_run_dir(base_dir: str | Path, experiment_name: str, seed: int) -> Path:
    timestamp = strftime("%Y%m%d-%H%M%S")
    run_dir = Path(base_dir) / f"{timestamp}-{experiment_name}-seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def configure_logger(run_dir: Path) -> logging.Logger:
    logger = logging.getLogger("lie_economy")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    file_handler = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    return logger


def close_logger(logger: logging.Logger) -> None:
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)


def write_json(path: Path, payload: object) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def append_jsonl(path: Path, payload: object) -> None:
    with path.open("a", encoding="utf-8") as handle:
        json.dump(payload, handle, sort_keys=True)
        handle.write("\n")


def write_metrics_csv(path: Path, rows: Iterable[dict[str, float]]) -> None:
    rows = list(rows)
    if not rows:
        return

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
