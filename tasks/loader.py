# tasks/loader.py
"""
Task loaders for GAIA and SWE-Bench.

GAIA:      Loads from HuggingFace datasets (gaia-benchmark/GAIA).
SWE-Bench: Loads from HuggingFace datasets (princeton-nlp/SWE-bench_Lite or full).

Both return a list of dicts with keys:
  - task_id   (str)
  - task_text (str)   -- the question or issue description
  - answer    (str)   -- ground truth for scoring
  - source    (str)   -- "gaia" | "swe_bench"
"""

from __future__ import annotations
import re
import hashlib
from typing import Iterator


def load_gaia(level: int = 1, num_tasks: int = 20) -> list[dict]:
    """
    Load GAIA tasks from HuggingFace.

    Args:
        level:     Difficulty level (1, 2, or 3).
        num_tasks: Maximum number of tasks to return.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError("Run: pip install datasets")

    ds = load_dataset(
        "gaia-benchmark/GAIA",
        name=f"2023_level{level}",
        split="validation",
        trust_remote_code=True,
    )

    tasks = []
    for i, row in enumerate(ds):
        if i >= num_tasks:
            break
        tasks.append({
            "task_id": f"gaia_l{level}_{i:04d}",
            "task_text": row.get("Question", ""),
            "answer": str(row.get("Final answer", "")),
            "source": "gaia",
            "level": level,
        })
    return tasks


def load_swe_bench(split: str = "lite", num_tasks: int = 20) -> list[dict]:
    """
    Load SWE-Bench tasks from HuggingFace.

    Args:
        split:     "lite" (princeton-nlp/SWE-bench_Lite) or
                   "full" (princeton-nlp/SWE-bench).
        num_tasks: Maximum number of tasks to return.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError("Run: pip install datasets")

    repo = "princeton-nlp/SWE-bench_Lite" if split == "lite" else "princeton-nlp/SWE-bench"
    ds = load_dataset(repo, split="test")

    tasks = []
    for i, row in enumerate(ds):
        if i >= num_tasks:
            break
        problem = (
            f"Repository: {row.get('repo', '')}\n"
            f"Issue: {row.get('problem_statement', '')}"
        )
        tasks.append({
            "task_id": row.get("instance_id", f"swe_{i:04d}"),
            "task_text": problem,
            "answer": row.get("patch", ""),   # ground truth patch
            "source": "swe_bench",
            "repo": row.get("repo", ""),
        })
    return tasks


def load_tasks(cfg: dict) -> list[dict]:
    """Load tasks according to the config dict."""
    tasks: list[dict] = []

    task_cfg = cfg.get("tasks", {})

    if task_cfg.get("gaia", {}).get("enabled", True):
        g = task_cfg["gaia"]
        tasks += load_gaia(
            level=g.get("level", 1),
            num_tasks=g.get("num_tasks", 20),
        )

    if task_cfg.get("swe_bench", {}).get("enabled", True):
        s = task_cfg["swe_bench"]
        tasks += load_swe_bench(
            split=s.get("split", "lite"),
            num_tasks=s.get("num_tasks", 20),
        )

    return tasks
