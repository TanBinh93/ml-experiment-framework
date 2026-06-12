from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Any


class CSVLogger:
    """Simple CSV logger for training metrics."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.header_written = self.path.exists()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, data: Dict[str, Any]) -> None:
        with self.path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(data.keys()))
            if not self.header_written:
                writer.writeheader()
                self.header_written = True
            writer.writerow(data)
