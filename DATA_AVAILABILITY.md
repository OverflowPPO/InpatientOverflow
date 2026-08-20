# Experimental data availability and provenance

The replication package separates lightweight code from large experimental
artifacts. The public GitHub repository may be distributed as code-only, while
large result artifacts are provided as optional release archives. After an
artifact archive is downloaded and extracted into the repository root, the
directories described below become available.

The experimental artifacts are divided into two groups with different
provenance.

## Published results

`published_results/` contains the packaged artifacts used to recompute the
maintained paper tables and figures from archived result data. In a code-only
checkout, this directory may be absent until the optional published-results
archive is downloaded from the project release page. Depending on the result,
an entry may contain:

- the cost sequence used to compute a table entry or plotted point;
- the corresponding trained model checkpoint;
- other intermediate data required by the analysis;
- statistical or plotting code; and
- the final generated figure.

Appendix coverage in this release is selective. The appendix entries listed in
`RESULTS_INDEX.md` include the packaged inputs and code needed for reproduction
from this archive. Other appendix results remain part of the paper record but
are outside the packaged appendix-reproduction scope of this release.

## Retrained replication

`retrained_replication/` contains independent retraining runs for two principal
numerical results in the main paper:

- Table 3, comparing PPO and ADP in the five-pool system; and
- Figure 4, reporting PPO training trajectories in the ten- and twenty-pool
  systems.

`retrained_replication/` contains the documented training configurations,
complete retained training trajectories, trained model checkpoints, simulation
outputs, statistical summaries, and comparisons with the published results. In
a code-only checkout, this directory may be absent until the optional
retrained-replication archive is downloaded from the project release page.

The PPO retraining runs are not synthetic reconstructions of the published cost
sequences. They are new training runs using the documented experiment
configurations. Comparisons with the published values are performed after
training. Where a checkpoint closest to a published value is identified, that
identification is reported only as a comparison; the complete training
trajectory and the best observed performance are retained as well.

The Table 3 ADP row is covered by the published-results artifacts. The
retrained-replication archive contains independent PPO retraining artifacts and
does not introduce a separate retrained ADP benchmark row. The packaged Table
3 retrained PPO row is based on final retained checkpoints evaluated for
1,000,000 simulation days per setting.

## Interpretation

The code-only repository supports installation checks, source inspection,
custom experiments, and smoke tests. `published_results/`, when downloaded,
supports reproduction of reported tables and figures from packaged paper-result
artifacts. `retrained_replication/`, when downloaded, supports an approximate,
independently rerun replication of the main experiments. The two artifact
directories should not be treated as interchangeable, and files should retain
their provenance when reused.
