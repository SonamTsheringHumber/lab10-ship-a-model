"""An append-only run log in runs/runs.jsonl."""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def git_commit() -> str:
    """The current Git commit, or 'unknown' outside a repository."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


class RunLog:
    def __init__(self, runs_dir: str | Path):
        self.path = Path(runs_dir) / "runs.jsonl"

    def log(
        self,
        name: str,
        settings: dict[str, Any],
        fingerprint: str,
        metrics: dict[str, Any],
    ) -> dict[str, Any]:
        record = {
            "run_id": f"{len(self.read()) + 1:04d}",
            "name": name,
            "time": datetime.now(UTC).isoformat(timespec="seconds"),
            "code_version": git_commit(),
            "data_fingerprint": fingerprint,
            "settings": settings,
            "valid_metrics": metrics,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
        return record

    def read(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        lines = self.path.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines if line.strip()]

    def best(self, metric: str, exclude_baseline: bool = True) -> dict[str, Any]:
        runs = [
            r
            for r in self.read()
            if not (exclude_baseline and r["settings"].get("model_type") == "baseline")
        ]
        if not runs:
            raise LookupError(f"No runs logged in {self.path}")
        return max(runs, key=lambda r: r["valid_metrics"][metric])
