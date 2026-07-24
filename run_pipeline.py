import argparse
import json
import os
import subprocess
import sys


def run_command(command, env=None):
    print("\n$ " + " ".join(command), flush=True)
    subprocess.run(command, check=True, env=env)


def build_parser():
    p = argparse.ArgumentParser(
        description="Run basis precomputation (Vs or Vd) then main training."
    )
    p.add_argument(
        "--pool_config",
        default=os.environ.get("PARAM_POOL_CONFIG", "10"),
        choices=["2", "5", "10", "20"],
        help="pool configuration module (sets PARAM_POOL_CONFIG)",
    )
    p.add_argument(
        "--compute_vs_num_cpu",
        type=int,
        default=20,
        help="worker processes inside Compute_Vs.py multiprocessing stages",
    )
    p.add_argument(
        "--force_compute_v_single",
        action="store_true",
        help="recompute V_single even if output already exists",
    )

    p.add_argument("--max_epoch", type=int, default=1000)
    p.add_argument("--num_cpu", type=int, default=10)
    p.add_argument("--NN_choice", type=str, default="2")
    p.add_argument("--max_epoch_NN", type=int, default=20)
    p.add_argument("--num_hidden", type=int, default=1)
    p.add_argument("--lr", type=float, default=0.0001)
    p.add_argument("--clip", type=float, default=0.3)
    p.add_argument("--wider", type=int, default=2)
    p.add_argument("--basis_function", type=str, default="Vs", choices=["Vs", "Vd"])
    p.add_argument("--memory_window", type=int, default=1)
    p.add_argument("--initial_policy", type=str, default="empirical")
    p.add_argument(
        "--max_iter",
        type=int,
        default=None,
        help=(
            "explicit fixed number of training-loop iterations; when omitted, "
            "use the paper's adjacent-cost stopping rule"
        ),
    )
    p.add_argument(
        "--gap_tolerance",
        type=float,
        default=0.1,
        help="paper stopping tolerance delta (default: 0.1)",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="resume from the iteration-level state saved by a previous matching run",
    )
    p.add_argument(
        "--resume_from",
        default=None,
        help="load a checkpoint with matching scientific settings but a different actor/day split",
    )
    p.add_argument(
        "--resume_allow_optimizer_change",
        action="store_true",
        help="with --resume_from, allow only clip and NN-epoch changes for a labeled branch",
    )
    p.add_argument(
        "--run_tag",
        default="",
        help="suffix for output/model names (for example, 4x25k)",
    )
    p.add_argument(
        "--final_simulation_only",
        action="store_true",
        help="evaluate the last iteration rollout but do not fit Vd or update PPO",
    )
    p.add_argument(
        "--patient_flow_timing",
        choices=["hourly", "epoch_end"],
        default="hourly",
    )
    p.add_argument(
        "--full_share_routing",
        choices=["random", "two_tier"],
        default="two_tier",
    )
    p.add_argument("--sparse_decomp", action="store_true")
    p.add_argument("--qmax", type=int, default=60)
    p.add_argument(
        "--simulation_qmax", type=int, default=None,
        help="queue cap used by the actual simulation (set with --decomp_qmax)",
    )
    p.add_argument(
        "--decomp_qmax", type=int, default=None,
        help="smaller projected queue cap used only by Vd (set with --simulation_qmax)",
    )
    p.add_argument("--vd_workers", type=int, default=5)
    p.add_argument("--simplified", dest="simplified", action="store_true")
    p.add_argument("--no-simplified", dest="simplified", action="store_false")
    p.set_defaults(simplified=True)
    return p


def training_dict_from_args(args):
    config = {
        "max_epoch": args.max_epoch,
        "num_cpu": args.num_cpu,
        "NN_choice": args.NN_choice,
        "max_epoch_NN": args.max_epoch_NN,
        "num_hidden": args.num_hidden,
        "lr": args.lr,
        "clip": args.clip,
        "wider": args.wider,
        "basis_function": args.basis_function,
        "memory_window": args.memory_window,
        "initial_policy": args.initial_policy,
        "simplified": args.simplified,
        "max_iter": args.max_iter,
        "gap_tolerance": args.gap_tolerance,
        "resume": args.resume,
        "resume_from": args.resume_from,
        "resume_allow_optimizer_change": args.resume_allow_optimizer_change,
        "run_tag": args.run_tag,
        "sparse_decomp": args.sparse_decomp,
    }
    # hourly is the default patient-flow timing and is intentionally omitted
    # from saved training configurations. Record only the non-default mode.
    if args.patient_flow_timing == "epoch_end":
        config["patient_flow_timing"] = "epoch_end"
    # two_tier is the default routing order and is intentionally omitted from
    # saved training configurations. Record only the non-default random mode.
    if args.full_share_routing == "random":
        config["full_share_routing"] = "random"
    # Omit these keys in legacy --qmax mode so existing resume signatures remain valid.
    if args.simulation_qmax is not None:
        config["simulation_qmax"] = args.simulation_qmax
        config["decomp_qmax"] = args.decomp_qmax
    if args.final_simulation_only:
        config["final_simulation_only"] = True
    return config


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.qmax < 1:
        parser.error("--qmax must be at least 1")
    if args.max_iter is not None and args.max_iter < 1:
        parser.error("--max_iter must be at least 1")
    if args.gap_tolerance <= 0:
        parser.error("--gap_tolerance must be positive")
    if args.final_simulation_only and args.max_iter is None:
        parser.error("--final_simulation_only requires an explicit --max_iter")
    if (args.simulation_qmax is None) != (args.decomp_qmax is None):
        parser.error("--simulation_qmax and --decomp_qmax must be specified together")
    if args.simulation_qmax is not None:
        if args.simulation_qmax < 1 or args.decomp_qmax < 1:
            parser.error("both qmax values must be at least 1")
        if args.decomp_qmax > args.simulation_qmax:
            parser.error("--decomp_qmax cannot exceed --simulation_qmax")
    if args.vd_workers < 1:
        parser.error("--vd_workers must be at least 1")
    project_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(project_dir)

    env_base = os.environ.copy()
    env_base["PARAM_POOL_CONFIG"] = args.pool_config
    env_base["MAIN_TRAINING_CONFIG"] = json.dumps(training_dict_from_args(args))
    env_base["PARAM_QMAX"] = str(
        args.decomp_qmax if args.decomp_qmax is not None else args.qmax
    )
    env_base["VD_WORKERS"] = str(args.vd_workers)
    if args.sparse_decomp:
        env_base["SPARSE_VD"] = "1"

    basis_function = args.basis_function

    if args.resume or args.resume_from:
        print("\nSkipping basis precomputation for a matching resumed run.", flush=True)
    elif basis_function == "Vs":
        env = env_base.copy()
        env["PARAM_LOAD_V_SINGLE"] = "0"
        env["PARAM_2POOL_LOAD_V_SINGLE"] = "0"
        cmd = [sys.executable, "Compute_Vs.py", "--num_cpu", str(args.compute_vs_num_cpu)]
        if args.force_compute_v_single:
            cmd.append("--force")
        run_command(cmd, env=env)
    elif basis_function == "Vd":
        env = env_base.copy()
        env["PARAM_LOAD_V_SINGLE"] = "0"
        run_command([sys.executable, "Compute_Vdecomp.py"], env=env)

    env = env_base.copy()
    if basis_function == "Vd":
        env["PARAM_LOAD_V_SINGLE"] = "0"
    run_command([sys.executable, "main.py"], env=env)


if __name__ == "__main__":
    main()
