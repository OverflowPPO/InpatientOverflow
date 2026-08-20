"""Cost-only long evaluation of a saved balanced five-pool PPO checkpoint."""
import argparse
import collections
import hashlib
import os
import pickle
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

# Fixed-policy evaluation does not use the LSTD V_single basis.
os.environ["PARAM_LOAD_V_SINGLE"] = "0"

from experiment_config import N, num_epoch, num_pool  # noqa: E402
from PPO import PPO, tf  # noqa: E402
from simulation import Simulation_merged  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--days", type=int, default=100000)
    parser.add_argument("--num-cpu", type=int, default=1)
    parser.add_argument("--output", required=True)
    parser.add_argument("--simplified", action="store_true")
    parser.add_argument(
        "--routing", choices=["random", "two_tier"], default="two_tier"
    )
    parser.add_argument(
        "--hidden-width",
        type=int,
        default=None,
        help="override the PPO hidden-layer width when evaluating archived checkpoints",
    )
    parser.add_argument("--simulation-qmax", type=int, default=50)
    parser.add_argument("--retain-training-trajectories", action="store_true")
    parser.add_argument("--record-decomp", action="store_true")
    parser.add_argument("--sparse-decomp", action="store_true")
    parser.add_argument(
        "--boundary-qmax", type=int, default=None,
        help="report how often epoch-level X reaches/exceeds N + this Vd queue cap",
    )
    args = parser.parse_args()

    input_cols = ([f"Q{i}" for i in range(1, num_pool + 1)] +
                  [f"Z{i}" for i in range(1, num_pool + 1)] +
                  [f"Y{i}" for i in range(1, num_pool + 1)])
    width = (
        args.hidden_width
        if args.hidden_width is not None
        else 2 * int(np.floor(np.sqrt(3 * num_pool * num_pool)))
    )
    ppo = PPO(input_cols, [width], 1000, 0.0001, 0.3, 30, True,
              simplified=args.simplified, clip_loc="out", mark="evaluation",
              NN_choice="2", gradient_clip=True, onehot=True)
    policy_info = [ppo.get_policy_network_info()]

    checkpoint = args.checkpoint.removesuffix(".meta")
    weights = collections.OrderedDict()
    with tf.Session() as sess:
        saver = tf.train.import_meta_graph(checkpoint + ".meta")
        saver.restore(sess, checkpoint)
        graph = tf.get_default_graph()
        for i in range(1, 3):
            for kind in ("weight", "bias"):
                name = f"predict/{kind}{i}"
                weights[name] = sess.run(graph.get_operation_by_name(name).outputs[0])
    tf.reset_default_graph()

    simulation = Simulation_merged(
        args.num_cpu, args.days, simplified=args.simplified,
        truncated=args.simulation_qmax, ppos=policy_info,
        record_decomp=args.record_decomp, patient_flow_timing="hourly",
        full_share_routing=args.routing, sparse_decomp=args.sparse_decomp,
        retain_training_trajectories=args.retain_training_trajectories,
        cost_only=not args.retain_training_trajectories and not args.record_decomp,
    )
    simulation_start = time.time()
    simulation.simulator("PPO", weights=[weights])
    simulation_seconds = time.time() - simulation_start
    average_cost = float(np.mean(simulation.costs) * num_epoch)
    boundary_observations = np.array([], dtype=np.int64)
    boundary_hits_ge = np.array([], dtype=np.int64)
    boundary_hits_gt = np.array([], dtype=np.int64)
    if args.boundary_qmax is not None:
        epoch_states = np.asarray(simulation.states)
        if epoch_states.ndim != 2 or epoch_states.shape[1] < num_pool:
            raise ValueError("epoch states were not retained for boundary diagnostics")
        epoch_x = epoch_states[:, :num_pool]
        boundary = np.asarray(N) + int(args.boundary_qmax)
        boundary_observations = np.full(num_pool, epoch_x.shape[0], dtype=np.int64)
        boundary_hits_ge = np.sum(epoch_x >= boundary, axis=0).astype(np.int64)
        boundary_hits_gt = np.sum(epoch_x > boundary, axis=0).astype(np.int64)
    decomp_fingerprints = np.array([
        hashlib.sha256(pickle.dumps(value, protocol=5)).hexdigest()
        for value in (
            simulation.decomp_tran,
            simulation.decomp_prob,
            simulation.decomp_avail,
        )
    ]) if args.record_decomp else np.array([])
    output_names = np.array([
        "states", "states_hour", "post_states", "post_states_hour",
        "overflow_in_system", "micro_patients_cls", "micro_actions",
        "probs", "next_initials", "patients", "weights",
    ])
    output_fingerprints = np.array([
        hashlib.sha256(pickle.dumps(value, protocol=5)).hexdigest()
        for value in (
            simulation.states, simulation.states_hour, simulation.post_states,
            simulation.post_states_hour, simulation.overflow_in_system,
            simulation.micro_patients_cls_all, simulation.micro_actions_all,
            simulation.probs, simulation.next_initials, simulation.patients,
            simulation.weights,
        )
    ])
    if args.output.endswith(".npy"):
        np.save(args.output, np.asarray(simulation.costs), allow_pickle=False)
    else:
        np.savez(
            args.output,
            costs=simulation.costs,
            average_cost=np.array(average_cost),
            days=np.array(args.days),
            checkpoint=np.array(checkpoint),
            truncation_rejections=np.array(simulation.truncation_rejections),
            retained_training_trajectories=np.array(args.retain_training_trajectories),
            simulation_seconds=np.array(simulation_seconds),
            recorded_decomp=np.array(args.record_decomp),
            decomp_fingerprints=decomp_fingerprints,
            output_names=output_names,
            output_fingerprints=output_fingerprints,
            boundary_qmax=np.array(-1 if args.boundary_qmax is None else args.boundary_qmax),
            boundary_observations=boundary_observations,
            boundary_hits_ge=boundary_hits_ge,
            boundary_hits_gt=boundary_hits_gt,
        )
    print("average cost", average_cost, flush=True)
    print("truncation rejections", simulation.truncation_rejections, flush=True)
    print("simulation seconds", simulation_seconds, flush=True)
    if args.boundary_qmax is not None:
        print("boundary hits >=", boundary_hits_ge, flush=True)
        print("boundary hits >", boundary_hits_gt, flush=True)
        print("boundary observations", boundary_observations, flush=True)


if __name__ == "__main__":
    main()
