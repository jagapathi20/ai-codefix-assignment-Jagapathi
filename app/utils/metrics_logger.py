# app/utils/metrics_logger.py

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

from app.config import settings

logger = logging.getLogger(__name__)


@dataclass
class MetricsRecord:
    """
    One row of metrics for a /local_fix request.
    """
    language: str
    cwe: str
    model_used: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    recipe_name: Optional[str] = None


class MetricsLogger:
    """
    Simple CSV metrics logger.

    - Appends one row per /local_fix request to logs/metrics.csv
    - Creates directory and file header if needed.
    """

    def __init__(self, log_dir: Optional[Path] = None, filename: str = "metrics.csv") -> None:
        self.log_dir: Path = log_dir or Path("logs")
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.file_path: Path = self.log_dir / filename
        self._ensure_header()

    def _ensure_header(self) -> None:
        """
        Ensure the CSV file exists and has a header row.
        """
        if not self.file_path.exists():
            logger.info(f"Creating metrics CSV file at: {self.file_path}")
            with self.file_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=[
                        "language",
                        "cwe",
                        "model_used",
                        "input_tokens",
                        "output_tokens",
                        "latency_ms",
                        "recipe_name",
                    ],
                )
                writer.writeheader()

    def log_metrics(self, record: MetricsRecord) -> None:
        """
        Append a metrics record as a new row in the CSV file.
        """
        row = asdict(record)
        try:
            with self.file_path.open("a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=row.keys(),
                )
                writer.writerow(row)
        except Exception:
            logger.exception("Failed to write metrics record to CSV.")


# Singleton instance to be used across the app
metrics_logger = MetricsLogger()
