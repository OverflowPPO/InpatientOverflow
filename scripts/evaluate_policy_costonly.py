"""Cost-only evaluation for a non-neural simulation policy."""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

# Fixed-policy evaluation does not use the LSTD V_single basis.
os.environ["PARAM_LOAD_V_SINGLE"] = "0"

from experiment_config import num_epoch  # noqa: E402
from simulation import Simulation_merged  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", required=True)
    parser.add_argument("--days", type=int, required=True)
    parser.add_argument("--num-cpu", type=int, default=1)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--routing", choices=["random", "two_tier"], default="two_tier"
    )
    parser.add_argument("--simulation-qmax", type=int, default=50)
    args = parser.parse_args()

    simulation = Simulation_merged(
        args.num_cpu,
        args.days,
        simplified=True,
        truncated=args.simulation_qmax,
        ppos=[],
        record_decomp=False,
        patient_flow_timing="hourly",
        full_share_routing=args.routing,
        sparse_decomp=False,
        retain_training_trajectories=False,
        cost_only=True,
    )
    started = time.time()
    simulation.simulator(args.policy)
    elapsed = time.time() - started
    costs = np.asarray(simulation.costs)
    np.save(args.output, costs, allow_pickle=False)

    print("policy", args.policy, flush=True)
    print("average cost", float(costs.mean() * num_epoch), flush=True)
    print("truncation rejections", simulation.truncation_rejections, flush=True)
    print("simulation seconds", elapsed, flush=True)


if __name__ == "__main__":
    main()
