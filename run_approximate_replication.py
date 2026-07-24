"""Laptop-friendly entry points for the three main retraining configurations."""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Preset:
    pool_config: str
    total_days_per_iteration: int
    default_workers: int
    default_vd_workers: int
    max_epoch_nn: int
    clip: float
    max_iter: int
    simplified: bool
    routing: str
    final_simulation_only: bool
    run_tag: str
    environment: dict[str, str]


PRESETS = {
    "5pool": Preset(
        pool_config="5",
        total_days_per_iteration=20_000,
        default_workers=1,
        default_vd_workers=5,
        max_epoch_nn=30,
        clip=0.3,
        max_iter=16,
        simplified=False,
        routing="two_tier",
        final_simulation_only=False,
        run_tag="approx_5pool_baseline",
        environment={
            "PARAM_5POOL_SCENARIO": "table3_unbalanced",
            "PARAM_5POOL_PHI": "30,35",
        },
    ),
    "10pool": Preset(
        pool_config="10",
        total_days_per_iteration=100_000,
        default_workers=4,
        default_vd_workers=5,
        max_epoch_nn=15,
        clip=0.5,
        max_iter=16,
        simplified=True,
        routing="two_tier",
        final_simulation_only=False,
        run_tag="approx_10pool_baseline",
        environment={},
    ),
    "20pool": Preset(
        pool_config="20",
        total_days_per_iteration=100_000,
        default_workers=4,
        default_vd_workers=2,
        max_epoch_nn=15,
        clip=0.5,
        max_iter=16,
        simplified=True,
        routing="random",
        final_simulation_only=False,
        run_tag="approx_20pool_baseline",
        environment={},
    ),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run a laptop-friendly approximate replication of the retained "
            "5-, 10-, or 20-pool retraining configuration."
        )
    )
    parser.add_argument("system", choices=PRESETS)
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help=(
            "Ray simulation actors. The per-actor horizon is adjusted so the "
            "retained total simulation days per iteration stay unchanged."
        ),
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=None,
        help="override the retained number of training-loop iterations",
    )
    parser.add_argument(
        "--run-tag",
        default=None,
        help="unique output suffix (a preset-specific tag is used by default)",
    )
    parser.add_argument(
        "--vd-workers",
        type=int,
        default=None,
        help=(
            "workers for Vd precomputation "
            "(defaults: 5pool=5, 10pool=5, 20pool=2)"
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the resolved environment and command without starting work",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help=(
            "run two iterations with only 1,000 total simulation days per "
            "iteration; this validates execution but is not a replication result"
        ),
    )
    return parser


def resolved_command(
    args: argparse.Namespace,
) -> tuple[list[str], dict[str, str], dict[str, object]]:
    preset = PRESETS[args.system]
    workers = preset.default_workers if args.workers is None else args.workers
    if workers < 1:
        raise ValueError("--workers must be at least 1")
    total_days_per_iteration = (
        1_000 if args.smoke_test else preset.total_days_per_iteration
    )
    if total_days_per_iteration % workers:
        raise ValueError(
            f"{total_days_per_iteration:,} simulation days are not "
            f"evenly divisible by {workers} workers"
        )
    days_per_actor = total_days_per_iteration // workers
    if args.max_iter is not None:
        max_iter = args.max_iter
    elif args.smoke_test:
        max_iter = 2
    else:
        max_iter = preset.max_iter
    if max_iter < 1:
        raise ValueError("--max-iter must be at least 1")
    vd_workers = preset.default_vd_workers if args.vd_workers is None else args.vd_workers
    if vd_workers < 1:
        raise ValueError("--vd-workers must be at least 1")
    if args.run_tag is not None:
        run_tag = args.run_tag
    elif args.smoke_test:
        run_tag = f"smoke_{args.system}"
    else:
        run_tag = preset.run_tag

    command = [
        sys.executable,
        str(ROOT / "run_pipeline.py"),
        "--pool_config",
        preset.pool_config,
        "--max_epoch",
        str(days_per_actor),
        "--num_cpu",
        str(workers),
        "--NN_choice",
        "2",
        "--max_epoch_NN",
        str(preset.max_epoch_nn),
        "--num_hidden",
        "1",
        "--lr",
        "0.0001",
        "--clip",
        str(preset.clip),
        "--wider",
        "2",
        "--basis_function",
        "Vd",
        "--memory_window",
        "1",
        "--initial_policy",
        "empirical",
        "--max_iter",
        str(max_iter),
        "--simulation_qmax",
        "50",
        "--decomp_qmax",
        "15",
        "--vd_workers",
        str(vd_workers),
        "--full_share_routing",
        preset.routing,
        "--sparse_decomp",
        "--run_tag",
        run_tag,
    ]
    command.append("--simplified" if preset.simplified else "--no-simplified")
    if preset.final_simulation_only:
        command.append("--final_simulation_only")

    environment = os.environ.copy()
    environment.update(preset.environment)
    summary = {
        "system": args.system,
        "smoke_test": args.smoke_test,
        "simulation_days_per_iteration": total_days_per_iteration,
        "workers": workers,
        "simulation_days_per_actor": days_per_actor,
        "training_loop_iterations": max_iter,
        "ppo_nn_epochs": preset.max_epoch_nn,
        "clip": preset.clip,
        "routing": preset.routing,
        "final_iteration_is_evaluation_only": preset.final_simulation_only,
        "simulation_qmax": 50,
        "decomposition_qmax": 15,
        "vd_precomputation_workers": vd_workers,
        "run_tag": run_tag,
    }
    return command, environment, summary


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        command, environment, summary = resolved_command(args)
    except ValueError as exc:
        parser.error(str(exc))

    print("Approximate-replication configuration:")
    for key, value in summary.items():
        print(f"  {key}: {value}")
    changed_environment = {
        key: environment[key] for key in PRESETS[args.system].environment
    }
    if changed_environment:
        print("Scenario environment:")
        for key, value in changed_environment.items():
            print(f"  {key}={value}")
    print("\nCommand:")
    print("  " + shlex.join(command))

    if args.dry_run:
        return
    subprocess.run(command, cwd=ROOT, env=environment, check=True)


if __name__ == "__main__":
    main()
