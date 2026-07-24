"""Reproduce maintained published-result outputs from archived artifacts."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
COMMANDS = {
    "table3": ROOT / "published_results/main/table3/reproduce_table3.py",
    "figure4": ROOT / "published_results/main/figure4/plot_figure4.py",
    "figure5_6": ROOT / "published_results/main/figure5_6/plot_figure5_6.py",
    "table5": ROOT / "published_results/main/table5/reproduce_table5.py",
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
        description="Reproduce main-paper outputs from archived result data."
    )
    parser.add_argument("result", choices=(*COMMANDS, "all"))
    args = parser.parse_args()
    selected = tuple(COMMANDS) if args.result == "all" else (args.result,)
    for name in selected:
        print(f"running published {name}: {COMMANDS[name]}", flush=True)
        run(COMMANDS[name])


if __name__ == "__main__":
    main()
