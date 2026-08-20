# Results index

This index maps the paper's numerical results to the corresponding artifacts
and replication status in this release.

Large result artifacts may be distributed outside the code-only GitHub
checkout. Paths under `published_results/` require the optional
published-results archive, and paths under `retrained_replication/` require the
optional retrained-replication archive, unless those directories are already
present in a full archival package.

## Main-paper results

| Result | Published artifacts | Retrained replication | Current status |
|---|---|---|---|
| Table 3 | `published_results/main/table3/` | `retrained_replication/table3/` | Published cost sequences reproduce the reported PPO and ADP statistics; retained PPO retraining histories/checkpoints are present for independent replication. |
| Figure 4 | `published_results/main/figure4/` | `retrained_replication/figure4/` | Published cost sequences reproduce the plotted values; complete retained ten- and twenty-pool retraining trajectories and comparison code are present. |
| Figures 5–6 | `published_results/main/figure5_6/` | Not currently retrained | Published scatter-point data, matched archived cost sequences, plotting notebook, and configuration table are present. |
| Table 5 | `published_results/main/table5/` | Not currently retrained | Published cost sequences and supporting analysis artifacts are present. |

## Appendix results

Appendix coverage in this release is selective. The organized packaged
coverage is:

| Result | Archived data | Model | Code | Final output | Reproduction status |
|---|---:|---:|---:|---:|---|
| Figure 9 sensitivity analysis | Yes, five- and ten-pool state/patient trajectories | Not required for plotting; the exact generating checkpoints are not uniquely identified | Historical notebook | Four PDFs | Plotted content reproducible; unified final-PDF driver not yet provided |
| Figure 10 policy visualization (x) | Constructed evaluation grid | Yes | Standalone script and notebook | PDF and PNG | Checkpoint-based final output reproducible |
| Figure 11 policy visualization (y) | Constructed evaluation grids | Yes | Standalone script and notebook | PDF and PNG | Checkpoint-based final output reproducible |
| Figure 12 Shapley analysis | State sample and saved SHAP values | Yes | Standalone script and notebook | Reproduced PNG panels | Plotted content reproducible; final PDF styling not yet reproduced |
| Remaining appendix results | Outside this release's packaged appendix scope | Outside this release's packaged appendix scope | Outside this release's packaged appendix scope | Paper outputs only | Not packaged for one-command reproduction in this release |

## Evidence categories

- **Published artifacts** reproduce a paper table or figure from packaged
  archived outputs. These are provided through the optional `published_results/`
  artifact archive in a code-only release.
- **Retrained replication** contains new PPO training runs based on documented
  configurations and compares the complete new trajectories with the paper.
  For Table 3, the packaged retrained PPO row uses final retained checkpoints
  evaluated for 1,000,000 simulation days per setting with the published Table
  3 batch-means confidence-interval convention.
  The Table 3 ADP row remains covered by the published-results artifacts, not
  by a separate retrained ADP benchmark. These files are provided through the
  optional `retrained_replication/` artifact archive in a code-only release.
- **Not currently retrained** means that no new training run is claimed for
  that result; the packaged published artifacts may still reproduce the
  reported output.

See `DATA_AVAILABILITY.md` for the provenance and interpretation of these
categories.
