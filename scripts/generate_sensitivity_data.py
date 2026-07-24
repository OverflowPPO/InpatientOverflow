"""Generate state and patient trajectories used by Figure 9 analyses."""

import argparse
import collections
import json
import os
import sys
import time

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a PPO checkpoint or benchmark policy and retain the "
            "hourly state/patient fields required by Figure 9."
        )
    )
    parser.add_argument("--pool", choices=["5", "10"], required=True)
    parser.add_argument(
        "--policy",
        choices=["ppo", "empirical", "full_share", "midnight"],
        required=True,
    )
    parser.add_argument(
        "--checkpoint",
        help="TensorFlow checkpoint prefix; required when --policy ppo",
    )
    parser.add_argument("--days", type=int, default=20000)
    parser.add_argument("--num-cpu", type=int, default=1)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--routing", choices=["random", "two_tier"], default="two_tier"
    )
    parser.add_argument("--simulation-qmax", type=int, default=50)
    parser.add_argument(
        "--five-pool-scenario",
        choices=["legacy", "table3_balanced", "table3_unbalanced"],
        default="legacy",
    )
    parser.add_argument(
        "--five-pool-phi",
        default=None,
        help="Optional five-pool overflow costs such as 30,35",
    )
    parser.add_argument(
        "--ten-pool-scenario",
        choices=["10pool_paper", "lowloadnewdep"],
        default="10pool_paper",
    )
    parser.add_argument(
        "--ten-pool-phi",
        default=None,
        help="Ten-pool within-department overflow costs such as 15,20",
    )
    args = parser.parse_args()
    if args.policy == "ppo" and not args.checkpoint:
        parser.error("--checkpoint is required when --policy ppo")
    if args.policy != "ppo" and args.checkpoint:
        parser.error("--checkpoint is only valid when --policy ppo")
    if args.days <= 0 or args.num_cpu <= 0:
        parser.error("--days and --num-cpu must be positive")
    return args


def load_checkpoint(checkpoint, ppo_class, tf_module, num_pool):
    input_cols = (
        [f"Q{i}" for i in range(1, num_pool + 1)]
        + [f"Z{i}" for i in range(1, num_pool + 1)]
        + [f"Y{i}" for i in range(1, num_pool + 1)]
    )
    width = 2 * int(np.floor(np.sqrt(3 * num_pool * num_pool)))
    ppo = ppo_class(
        input_cols, [width], 1000, 0.0001, 0.3, 30, True,
        simplified=True, clip_loc="out", mark="sensitivity_evaluation",
        NN_choice="2", gradient_clip=True, onehot=True,
    )
    checkpoint = checkpoint.removesuffix(".meta")
    weights = collections.OrderedDict()
    with tf_module.Session() as session:
        saver = tf_module.train.import_meta_graph(checkpoint + ".meta")
        saver.restore(session, checkpoint)
        graph = tf_module.get_default_graph()
        for layer in range(1, 3):
            for kind in ("weight", "bias"):
                name = f"predict/{kind}{layer}"
                weights[name] = session.run(
                    graph.get_operation_by_name(name).outputs[0]
                )
    tf_module.reset_default_graph()
    return checkpoint, [ppo.get_policy_network_info()], [weights]


def main():
    args = parse_args()
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, root)
    os.chdir(root)

    os.environ["PARAM_POOL_CONFIG"] = args.pool
    os.environ["PARAM_QMAX"] = str(args.simulation_qmax)
    # Fixed-policy simulation does not use the LSTD V_single basis. Avoid
    # requiring a cost-setting-specific training cache for evaluation.
    os.environ["PARAM_LOAD_V_SINGLE"] = "0"
    if args.pool == "5":
        os.environ["PARAM_5POOL_SCENARIO"] = args.five_pool_scenario
        if args.five_pool_phi:
            os.environ["PARAM_5POOL_PHI"] = args.five_pool_phi
    else:
        os.environ["PARAM_10POOL_SCENARIO"] = args.ten_pool_scenario
        if args.ten_pool_phi:
            os.environ["PARAM_10POOL_PHI"] = args.ten_pool_phi

    from experiment_config import N, num_epoch, num_pool
    from PPO import PPO, tf
    from simulation import Simulation_merged

    checkpoint = ""
    policy_infos = []
    weights = []
    if args.policy == "ppo":
        checkpoint, policy_infos, weights = load_checkpoint(
            args.checkpoint, PPO, tf, num_pool
        )

    simulator_policy = {
        "ppo": "PPO",
        "empirical": "empirical",
        "full_share": "full share",
        "midnight": "midnight",
    }[args.policy]
    simulation = Simulation_merged(
        args.num_cpu,
        args.days,
        simplified=True,
        truncated=args.simulation_qmax,
        ppos=policy_infos,
        record_decomp=False,
        patient_flow_timing="hourly",
        full_share_routing=args.routing,
        sparse_decomp=False,
        retain_training_trajectories=False,
        retain_hourly_trajectories=True,
        cost_only=False,
    )
    started = time.time()
    simulation.simulator(simulator_policy, weights=weights)
    elapsed = time.time() - started

    metadata = {
        "pool": int(num_pool),
        "policy": args.policy,
        "checkpoint": checkpoint,
        "days_per_actor": args.days,
        "num_cpu": args.num_cpu,
        "total_days": args.days * args.num_cpu,
        "num_epoch": int(num_epoch),
        "routing": args.routing,
        "patient_flow_timing": "hourly",
        "simulation_qmax": args.simulation_qmax,
        "five_pool_scenario": (
            args.five_pool_scenario if args.pool == "5" else None
        ),
        "five_pool_phi": args.five_pool_phi,
        "ten_pool_scenario": (
            args.ten_pool_scenario if args.pool == "10" else None
        ),
        "ten_pool_phi": args.ten_pool_phi,
        "capacity": np.asarray(N).tolist(),
        "simulation_seconds": elapsed,
        "truncation_rejections": int(simulation.truncation_rejections),
    }
    expected_hours = args.days * args.num_cpu * 24
    if len(simulation.states_hour) != expected_hours:
        raise RuntimeError(
            f"expected {expected_hours} hourly states, got "
            f"{len(simulation.states_hour)}"
        )
    if len(simulation.post_states_hour) != expected_hours:
        raise RuntimeError(
            f"expected {expected_hours} hourly post-states, got "
            f"{len(simulation.post_states_hour)}"
        )

    output = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(output), exist_ok=True)
    np.savez_compressed(
        output,
        costs=np.asarray(simulation.costs),
        states_hour=np.asarray(simulation.states_hour),
        post_states_hour=np.asarray(simulation.post_states_hour),
        overflow_in_system=np.asarray(simulation.overflow_in_system),
        patient=np.asarray(simulation.patients),
        metadata_json=np.array(json.dumps(metadata, sort_keys=True)),
    )
    print(json.dumps(metadata, indent=2), flush=True)
    print("saved", output, flush=True)


if __name__ == "__main__":
    main()
