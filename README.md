# Inpatient Overflow Simulation

This repository is the replication package for
[*Inpatient Overflow Management with Proximal Policy Optimization*](https://arxiv.org/abs/2410.13767)
and contains the simulation, reinforcement-learning, and documentation needed
to inspect and rerun the code.

The public GitHub repository is intended to be lightweight. Large result
artifacts are distributed separately as optional release downloads
rather than committed directly to Git. Readers who only want to inspect the
code, install the environment, or run a smoke test do not need these artifact
archives. Readers who want to reproduce archived paper figures and tables or
inspect retrained checkpoints should download the relevant artifact archive
from the project release page and extract it into the repository root:
https://github.com/OverflowPPO/InpatientOverflow/releases.

## Related paper

Jingjing Sun, Jim Dai, and Pengyi Shi. *Inpatient Overflow Management with Proximal Policy Optimization.* [arXiv:2410.13767](https://arxiv.org/abs/2410.13767).

## Repository Layout

Included in the code repository:

- `configs/`: scientific parameter modules for the 2-, 5-, 10-, and 20-pool
  systems. `experiment_config.py` selects one through `PARAM_POOL_CONFIG`.
- `simulation.py`, `PPO.py`, and `LSTD.py`: simulation environment, PPO policy
  update, and LSTD value-function estimation.
- `Compute_Vs.py` and `Compute_Vdecomp.py`: basis-feature precomputation.
- `main.py`: PPO/LSTD training loop.
- `run_pipeline.py`: lower-level command-line entry point for basis preparation
  and training.
- `run_approximate_replication.py`: laptop-oriented 5-, 10-, and 20-pool
  retraining presets.
- `reproduce_published.py`: unified entry point for rebuilding maintained
  main-paper tables and figures after the published-results artifact archive
  has been downloaded.
- `reproduce.py`: unified entry point for published-versus-retrained Table 3
  and Figure 4 comparisons after the retrained-replication artifact archive has
  been downloaded.
- `scripts/`: evaluation, statistics, and environment-check utilities.
- `tests/` and `.github/workflows/`: lightweight automated package checks.
- `Data/`, `Model/`, `logs/`, `evaluation_results/`, and `basis/`: runtime
  output and generated-cache locations. Large generated contents are excluded
  from Git unless deliberately included in a result directory.
- `DATA_AVAILABILITY.md` and `RESULTS_INDEX.md`: artifact provenance,
  availability, and result-by-result reproduction status.

Optional artifact directories, when downloaded and extracted:

- `published_results/`: archived cost sequences, intermediate inputs,
  plotting/statistical code, and outputs used for the paper.
- `retrained_replication/`: independently retrained configurations, training
  histories, checkpoints, outputs, and comparisons for Table 3 and Figure 4.

See [DATA_AVAILABILITY.md](DATA_AVAILABILITY.md) for the scope and provenance
of the archived and retrained experimental results.
See [RELEASE_ARTIFACTS.md](RELEASE_ARTIFACTS.md) for the optional release
downloads and extraction layout.

For a paper-concept-to-code guide, see
[IMPLEMENTATION_MAP.md](IMPLEMENTATION_MAP.md).

## Optional Artifact Downloads

The replication package is split into a lightweight code repository and
optional artifact archives:

- Code only: clone this repository. This is sufficient for environment checks,
  code inspection, custom experiments, and the smoke test below.
- Published-result artifacts: download `published_results` from the release
  page and extract it into the repository root to reproduce maintained paper
  tables and figures from archived cost sequences.
- Retrained-replication artifacts: download `retrained_replication` from the
  release page and extract it into the repository root to inspect retained
  retraining trajectories, checkpoints, and published-versus-retrained
  comparisons.

Artifact archives are available from the repository's GitHub Releases page:
https://github.com/OverflowPPO/InpatientOverflow/releases.

After extraction, the repository root should contain `published_results/`
and/or `retrained_replication/` directly. The maintained archived-output
commands are documented under "Reproduce published results from archived data";
the published-versus-retrained comparison commands are documented under
"Compare published and retrained results".

If you obtained a full package rather than the code-only GitHub repository,
these artifact directories may already be present.

## Setup

The tested environment is Python 3.12 on macOS. The code-only smoke test was
verified on an Apple M-series Mac with 16--64 GB RAM in CPU mode. Linux servers
are recommended for long experiments. Windows is not the primary tested
platform; Windows users may need to adapt virtual-environment activation
commands and Ray/TensorFlow runtime settings.

Create an isolated environment and install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt` covers the training pipeline and maintained
published-result reproduction scripts. To execute the packaged notebooks as
notebooks, install their additional interface and PyTorch dependency:

```bash
pip install -r requirements-notebooks.txt
```

Check the active environment before running an experiment:

```bash
python scripts/check_environment.py published
python scripts/check_environment.py training
```

## Quick Start

The following three entry points launch approximate replications of the
retained baseline retraining runs. They use the same scientific settings,
network architecture, PPO update parameters, total simulation budget per
iteration, queue limits, and training horizon as the corresponding retained
experiments. Training is stochastic and no training seed was fixed, so the
trajectory is not expected to match a retained trajectory point by point.

Before starting a long run, add `--dry-run` to print the fully resolved command
without computing anything.

### Smoke test first

Use the five-pool smoke test to validate the complete local pipeline before
launching a baseline run:

```bash
python run_approximate_replication.py 5pool --smoke-test
```

This uses two training-loop iterations and only 1,000 simulation days per
iteration. It exercises basis preparation, simulation, LSTD, PPO updating, and
artifact writing, but its output is only an installation/execution check and
must not be reported as a replication result. The first run can still spend
time preparing the Vd basis; later runs reuse compatible generated data.

Inspect the smoke-test command without executing it:

```bash
python run_approximate_replication.py 5pool --smoke-test --dry-run
```

### Five-pool baseline

This runs the Table 3 unbalanced-capacity baseline with overflow costs
`B = (30, 35)`, 20,000 simulation days per iteration, 30 PPO neural-network
epochs, clipping range 0.3, and 15 evaluated PPO rollout points after the
initial empirical-policy rollout:

```bash
python run_approximate_replication.py 5pool
```

The laptop preset uses one simulation worker, matching the retained
one-actor-by-20,000-day run.

### Ten-pool baseline

This runs the Figure 4 ten-pool baseline with 100,000 simulation days per
iteration, 15 PPO neural-network epochs, clipping range 0.5, and 15 evaluated
PPO rollout points after the initial empirical-policy rollout:

```bash
python run_approximate_replication.py 10pool
```

The laptop preset uses four workers with 25,000 days per actor while preserving
the retained 100,000-day total simulation budget per iteration. The ten-pool
preset uses the package's two-tier full-share routing convention.

### Twenty-pool baseline

This runs the Figure 4 twenty-pool baseline with retained legacy-random
full-share routing, 100,000 simulation days per iteration, 15 PPO
neural-network epochs, clipping range 0.5, and 15 evaluated PPO rollout points
after the initial empirical-policy rollout:

```bash
python run_approximate_replication.py 20pool
```

The laptop preset uses the retained four-actor-by-25,000-day split. All three
presets use a simulation queue limit of 50, a projected Vd queue limit of 15,
and sparse Vd storage. The five- and ten-pool presets use five Vd
precomputation workers by default. The twenty-pool preset uses two Vd
precomputation workers by default to reduce memory pressure during the largest
basis-construction step.

In the twenty-pool preset, rollout 0 is still the initial empirical policy.
When that empirical policy permits overflow, feasible overflow destinations
follow the retained legacy-random routing convention rather than the ten-pool
two-tier preferred-first convention.

Each entry point:

1. Runs `Compute_Vs.py` or `Compute_Vdecomp.py` according to `--basis_function` to prepare basis data under `basis/`. Existing generated files are reused unless you pass `--force_compute_v_single` (Vs path only).
2. Runs `main.py` with the same hyperparameters (passed via the `MAIN_TRAINING_CONFIG` environment variable).

Use `--workers` to fit the machine while preserving the total simulation
budget. The total must divide evenly by the worker count. Use `--vd-workers`
to adjust Vd precomputation parallelism. `--max-iter` can shorten a custom
run, and `--run-tag` can assign a different output suffix.

Generated training histories and checkpoints are written under `Data/` and
`Model/`. The preset-specific default run tags prevent the three baseline runs
from overwriting one another.

For custom experiments, use the lower-level interface documented by
`python run_pipeline.py --help`.

`main.py` can also be run directly; it uses the same built-in defaults as
`run_pipeline.py` unless `MAIN_TRAINING_CONFIG` is set.

### Resume an interrupted run

Rerun the same `run_pipeline.py` command with `--resume`. The command loads the
matching iteration-level state from `Data/` and continues after the last
completed iteration:

```bash
python run_pipeline.py [the original run arguments] --resume
```

Keep the original scientific settings and `--run_tag` unchanged so that the
saved state can be matched safely. For advanced branching from a particular
state file, see `python run_pipeline.py --help` for `--resume_from`.

### Run one iteration per process on resource-limited machines

Large 20-pool runs with long simulation horizons can create high transient
memory use on laptops, especially when Ray actors return rollout data, the Ray
object store aggregates results, and the Vd/LSTD design matrices are
constructed. On machines with limited memory, this can make execution extremely
slow even when the same configuration is feasible on a larger workstation or
server.

For these resource-limited settings, either reduce the total simulation days or
use fewer Vd/LSTD basis terms for exploratory runs, or run one complete
training-loop iteration per Python/Ray process. The latter strategy completes
simulation, LSTD fitting, PPO neural-network training, checkpointing, and resume
state saving for one target iteration, then exits so the operating system can
fully release Python and Ray memory before the next iteration starts.

The helper below defaults to the 20-pool approximate-replication settings and
continues through the saved iteration-level resume state:

```bash
scripts/run_iteration_by_iteration.sh 20pool
```

Useful overrides:

```bash
DRY_RUN=1 TOTAL_ITER=3 scripts/run_iteration_by_iteration.sh 20pool
TOTAL_ITER=3 scripts/run_iteration_by_iteration.sh 20pool
WORKERS=2 TOTAL_DAYS=50000 RUN_TAG=small_20pool_segmented scripts/run_iteration_by_iteration.sh 20pool
scripts/run_iteration_by_iteration.sh 10pool
```

The script preserves the total simulation-day budget per iteration by dividing
`TOTAL_DAYS` across `WORKERS`. `TOTAL_DAYS` must divide evenly by `WORKERS`.
Set `VD_WORKERS` to override the script's Vd precomputation worker default.

## Reproduce published results from archived data

The commands in this section use the archived cost sequences in
`published_results/`. They reproduce the reported statistics and figures
without retraining or rerunning the simulation.

These commands require the optional published-result artifact archive. If
`published_results/` is not present, download it from the project release page
and extract it into the repository root before running the commands below.

Reproduce all maintained main-paper outputs in one command:

```bash
python reproduce_published.py all
```

Individual results can be selected with `table3`, `figure4`, `figure5_6`, or
`table5`. The equivalent direct commands are listed below.

Reproduce the published Table 3 averages and confidence intervals:

```bash
python published_results/main/table3/reproduce_table3.py
```

Reproduce both published Figure 4 panels:

```bash
python published_results/main/figure4/plot_figure4.py
```

Reproduce the published Table 5 averages and confidence intervals:

```bash
python published_results/main/table5/reproduce_table5.py
```

Reproduce the four published Figure 5/6 panels:

```bash
python published_results/main/figure5_6/plot_figure5_6.py
```

Appendix results with sufficient packaged inputs are organized by figure
under `published_results/appendix/`. Appendix coverage in this release is
selective; see `RESULTS_INDEX.md` for the appendix results with packaged
inputs, code, and outputs. Each organized result directory documents its
inputs, calculation, and outputs.

## Compare published and approximated replication results

The independently retrained Table 3 and Figure 4 results are stored under
`retrained_replication/`. These commands require the optional retrained-
replication artifact archive. If `retrained_replication/` is not present,
download it from the project release page and extract it into the repository
root before running the commands below.

Generate the packaged comparisons with:

```bash
python reproduce.py table3
python reproduce.py figure4
```

Run both comparisons with:

```bash
python reproduce.py all
```

Full retraining and long simulation require substantially more compute. Their
configurations, checkpoints, and retained trajectories are provided under
`retrained_replication/`; the approximate-replication entry points are
documented in Quick Start above.

For Table 3, `retrained_replication/table3/` contains independently retrained
PPO trajectories and final retained checkpoint evaluations. The packaged Table
3 retrained-replication values use 1,000,000 simulation days per setting and
the same batch-means confidence-interval convention as the published Table 3
artifact. The ADP row is covered by the published-results artifact rather than
by a separate retrained ADP benchmark.
