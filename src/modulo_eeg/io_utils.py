from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


def make_run_dir(run_root: str) -> Path:
    run_id = time.strftime("%Y%m%d_%H%M%S")
    out_dir = Path(run_root) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def write_json(path: Path, obj: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def append_csv_row(path: Path, header: list[str], row: dict[str, Any]) -> None:
    exists = path.exists()
    with open(path, "a", encoding="utf-8") as f:
        if not exists:
            f.write(",".join(header) + "\n")
        f.write(",".join(str(row[h]) for h in header) + "\n")
