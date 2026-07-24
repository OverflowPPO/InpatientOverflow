# Implementation Map

This file maps paper concepts to code locations for readers who want to inspect
the implementation.

| Paper concept | Primary implementation location |
|---|---|
| Five-, ten-, and twenty-pool model settings | `configs/pool_5.py`, `configs/pool_10.py`, `configs/pool_20.py`; selected by `experiment_config.py` through `PARAM_POOL_CONFIG` |
| Experiment orchestration and scientific run settings | `run_approximate_replication.py` for maintained presets; `run_pipeline.py` for the lower-level command interface |
| PPO/LSTD training loop | `main.py`, which alternates simulation, LSTD value estimation, PPO policy update, and checkpoint/output writing |
| Discrete-event inpatient overflow simulator | `simulation.py`, especially the `Simulation` Ray actor and `Simulation_merged` rollout aggregator |
| Atomic overflow assignment | `simulation.py`, especially `Simulation.__atomic_overflow()` and `Simulation.__micro_process()` |
| Benchmark policies such as complete-overflow, empirical, midnight, and no-overflow behavior | `simulation.py`, especially `Simulation.__full_share()`, `Simulation.__no_share()`, and `Simulation.__micro_policy()`; batch benchmark evaluation is in `scripts/evaluate_benchmarks.py` |
| PPO policy network and clipped objective | `PPO.py`, especially `PPO.__define_NN()`, `PPO.batch_inputs()`, and `PPO.NN_train()` |
| Partially-shared policy network used in the main experiments | `main.py` with `NN_choice == "2"`; `PPO.py` implements the corresponding output dimension `num_epoch * num_pool**2` and epoch-specific action indexing |
| Fully-connected and fully-separate policy-network variants | `main.py` and `PPO.py` under `NN_choice == "1"` and `NN_choice == "3"` |
| LSTD value-function approximation and advantage estimates | `LSTD.py`, especially `LSTD.LSTD_fit()` and `LSTD.predict_hatA()`; basis columns are assembled in `main.py` |
| Queueing-informed basis functions | `Compute_Vs.py` for `V_single`; `Compute_Vdecomp.py` for decomposed `Vd`; selected through `--basis_function Vs` or `--basis_function Vd` |
| Stopping rule for unconstrained long runs | `stopping_criteria.py`; `run_pipeline.py` exposes `--gap_tolerance` and optional `--max_iter` |
| Published-result recomputation from archived artifacts | `reproduce_published.py` and scripts under `published_results/`, after downloading the optional published-results artifact archive |
| Published-versus-retrained comparisons | `reproduce.py` and scripts under `retrained_replication/`, after downloading the optional retrained-replication artifact archive |
