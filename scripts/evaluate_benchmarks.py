"""Evaluate benchmark policies without training or modifying saved models."""
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# Benchmark simulation does not use the LSTD V_single basis.
os.environ["PARAM_LOAD_V_SINGLE"] = "0"

from experiment_config import Qmax, num_epoch, num_pool
from simulation import Simulation_merged
from scripts.simulation_statistics import (
    DEFAULT_BLOCK_DAYS,
    DEFAULT_CONFIDENCE_LEVEL,
    summarize_daily_costs,
)


def main():
    days = int(os.environ.get("BENCHMARK_DAYS", "2000"))
    actors = int(os.environ.get("BENCHMARK_ACTORS", "1"))
    policies = [x.strip() for x in os.environ.get(
        "BENCHMARK_POLICIES", "empirical,full share,midnight"
    ).split(",") if x.strip()]
    timing = os.environ.get("BENCHMARK_TIMING", "hourly")
    routing = os.environ.get("BENCHMARK_ROUTING", "two_tier")
    output = os.environ.get(
        "BENCHMARK_OUTPUT", f"Data/benchmark_{num_pool}pool_{actors}x{days}.json"
    )
    block_days = int(os.environ.get(
        "BENCHMARK_BLOCK_DAYS", str(DEFAULT_BLOCK_DAYS)
    ))
    confidence_level = float(os.environ.get(
        "BENCHMARK_CONFIDENCE_LEVEL", str(DEFAULT_CONFIDENCE_LEVEL)
    ))
    save_epoch_costs = os.environ.get("BENCHMARK_SAVE_EPOCH_COSTS", "0") == "1"
    epoch_only = os.environ.get("BENCHMARK_EPOCH_ONLY", "0") == "1"
    if epoch_only and len(policies) != 1:
        raise ValueError("BENCHMARK_EPOCH_ONLY requires exactly one policy")

    summary = {
        "config": {
            "num_pool": num_pool,
            "actors": actors,
            "days_per_actor": days,
            "total_days": actors * days,
            "qmax": int(Qmax[0]),
            "timing": timing,
            "routing": routing,
        },
        "policies": {},
    }
    daily_cost_output = {}
    for policy in policies:
        simulation = Simulation_merged(
            actors, days, simplified=True, truncated=Qmax[0], ppos=[],
            record_decomp=False, patient_flow_timing=timing,
            full_share_routing=routing, sparse_decomp=False,
        )
        started = time.time()
        simulation.simulator(policy)
        epoch_costs = np.asarray(simulation.costs, dtype=float)
        daily_costs = epoch_costs.reshape(-1, num_epoch).sum(axis=1)
        statistics = summarize_daily_costs(
            daily_costs,
            block_days=block_days,
            confidence_level=confidence_level,
        )
        block_means = statistics.pop("block_means")
        result = {
            **statistics,
            "daily_cost_sd": float(daily_costs.std(ddof=1)),
            "truncation_rejections": int(simulation.truncation_rejections),
            "seconds": float(time.time() - started),
        }
        summary["policies"][policy] = result
        output_key = policy.replace(" ", "_")
        if epoch_only:
            os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
            epoch_output = os.path.splitext(output)[0] + "_epoch_costs.npy"
            np.save(epoch_output, epoch_costs)
            print("saved", epoch_output, flush=True)
            continue
        daily_cost_output[output_key] = daily_costs
        if save_epoch_costs:
            daily_cost_output[output_key + "_epoch_costs"] = epoch_costs
        daily_cost_output[output_key + "_block_means"] = block_means
        print(policy, json.dumps(result), flush=True)

    if epoch_only:
        return
    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    npz_output = os.path.splitext(output)[0] + ".npz"
    np.savez(npz_output, **daily_cost_output, summary_json=np.array(json.dumps(summary)))
    print(json.dumps(summary, indent=2), flush=True)
    print("saved", output, npz_output, flush=True)


if __name__ == "__main__":
    main()
