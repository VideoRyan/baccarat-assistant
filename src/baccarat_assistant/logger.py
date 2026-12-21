"""Hand logging to CSV and JSON Lines.

Each completed hand is appended to ``<log_dir>/<shoe_id>.csv`` and
``<log_dir>/<shoe_id>.jsonl``.  Corrections (overrides of a hand that was
already logged) are appended as additional records with ``record_type`` set to
``correction`` and a bumped ``revision`` so the audit trail is preserved.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

CSV_FIELDS: list[str] = [
    "timestamp",
    "record_type",
    "revision",
    "shoe_id",
    "hand_number",
    "player_cards",
    "banker_cards",
    "player_total",
    "banker_total",
    "outcome",
    "natural",
    "player_pair",
    "banker_pair",
    "confidences",
    "min_confidence",
    "overrides",
]


class ShoeLogger:
    """Append-only logger writing both CSV and JSONL per shoe."""

    def __init__(self, log_dir: str | Path = "logs") -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

    def csv_path(self, shoe_id: str) -> Path:
        return self.log_dir / f"{shoe_id}.csv"

    def jsonl_path(self, shoe_id: str) -> Path:
        return self.log_dir / f"{shoe_id}.jsonl"

    def log_hand(self, record: dict[str, Any]) -> None:
        """Append one hand record (see :data:`CSV_FIELDS`) to CSV and JSONL."""
        shoe_id = str(record["shoe_id"])
        csv_file = self.csv_path(shoe_id)
        new_file = not csv_file.exists()
        with csv_file.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS, extrasaction="ignore")
            if new_file:
                writer.writeheader()
            row = dict(record)
            # Flatten nested structures for CSV readability.
            for key in ("player_cards", "banker_cards"):
                if isinstance(row.get(key), (list, tuple)):
                    row[key] = " ".join(str(c) for c in row[key])
            if isinstance(row.get("confidences"), dict):
                row["confidences"] = ";".join(f"{k}={v:.3f}" for k, v in row["confidences"].items())
            if isinstance(row.get("overrides"), (list, tuple)):
                row["overrides"] = json.dumps(list(row["overrides"]), separators=(",", ":"))
            writer.writerow(row)
        with self.jsonl_path(shoe_id).open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def read_jsonl(self, shoe_id: str) -> list[dict[str, Any]]:
        path = self.jsonl_path(shoe_id)
        if not path.exists():
            return []
        with path.open(encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]
