"""Append-only experiments log (plan section 8): every run, including failed and worse ones."""

from __future__ import annotations

import csv
import json
import subprocess
from datetime import UTC, datetime

from app.agents.fundamentals.evaluation.config import EXPERIMENTS_LOG, LOCK_CUTOFF, unlocked
from app.core.config import REPO_ROOT

FIELDS = ["run_id", "timestamp_utc", "phase", "git_commit", "git_dirty", "lock_cutoff",
          "unlocked", "status", "config", "metrics", "note"]


def _git() -> tuple[str, bool]:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True,
                                text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=REPO_ROOT,
                                    capture_output=True, text=True, check=True).stdout.strip())
        return commit, dirty
    except (OSError, subprocess.CalledProcessError):
        return "unknown", True


def log_run(phase: str, status: str, config: dict, metrics: dict, note: str = "") -> str:
    """Append one row; never rewrites earlier rows."""
    EXPERIMENTS_LOG.parent.mkdir(parents=True, exist_ok=True)
    new = not EXPERIMENTS_LOG.exists()
    now = datetime.now(UTC)
    commit, dirty = _git()
    run_id = f"{phase}-{now.strftime('%Y%m%dT%H%M%S')}"
    with EXPERIMENTS_LOG.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({"run_id": run_id, "timestamp_utc": now.isoformat(timespec="seconds"),
                    "phase": phase, "git_commit": commit, "git_dirty": dirty,
                    "lock_cutoff": LOCK_CUTOFF.isoformat(), "unlocked": unlocked(),
                    "status": status, "config": json.dumps(config, default=str),
                    "metrics": json.dumps(metrics, default=str), "note": note})
    return run_id
