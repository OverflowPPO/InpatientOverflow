"""Unified entry point for the packaged replication analyses."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
COMMANDS = {
    "table3": ROOT / "retrained_replication" / "table3" /
    "build_table3_comparison.py",
    "figure4": ROOT / "retrained_replication" / "figure4" / "comparison" /
    "plot_published_vs_retrained.py",
}


def run(script: Path) -> None:
    environment = os.environ.copy()
    environment.setdefault("MPLBACKEND", "Agg")
    environment.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib-cache"))
    subprocess.run(
        [sys.executable, str(script)],
        cwd=ROOT,
        env=environment,
        check=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproduce curated analyses from the replication package."
    )
    parser.add_argument(
        "result",
        choices=("table3", "figure4", "all"),
    )
    args = parser.parse_args()
    selected = (
        ("table3", "figure4")
        if args.result == "all"
        else (args.result,)
    )
    for name in selected:
        print(f"running {name}: {COMMANDS[name]}", flush=True)
        run(COMMANDS[name])


if __name__ == "__main__":
    main()
