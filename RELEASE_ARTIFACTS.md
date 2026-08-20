# Release Artifacts

This replication package is distributed as a lightweight code repository plus
optional result-artifact downloads.

Artifact archives are available from the repository's GitHub Releases page:
https://github.com/OverflowPPO/InpatientOverflow/releases.

## Assets

| Asset | Approximate local size | Contents | Required for |
|---|---:|---|---|
| Code repository | small | Source code, environment files, tests, documentation, smoke-test entry points | Code inspection, environment setup, smoke tests, custom runs |
| `published_results` archive | 898 MB | Packaged paper-result cost sequences, plotting/statistical scripts, generated tables and figures | `python reproduce_published.py all` |
| `retrained_replication` archive | 278 MB | Independent PPO retraining trajectories, checkpoints, comparison scripts, generated comparison outputs | `python reproduce.py all` |

## Extraction Layout

Extract optional artifacts into the repository root. After extraction, the
directory layout should be:

```text
InpatientOverflow/
  README.md
  reproduce_published.py
  reproduce.py
  published_results/
  retrained_replication/
```

Avoid nested paths such as:

```text
InpatientOverflow/published_results/published_results/
InpatientOverflow/retrained_replication/retrained_replication/
```

## Verification Commands

Code-only checkout:

```bash
python scripts/check_environment.py published
python scripts/check_environment.py training
python -m unittest discover -s tests -v
python run_approximate_replication.py 5pool --smoke-test --dry-run
```

With the `published_results` artifact extracted:

```bash
python reproduce_published.py all
```

With the `retrained_replication` artifact extracted:

```bash
python reproduce.py all
```

On the tested local environment, the archived-result reproduction commands
complete in seconds. Full retraining and long simulation runs require
substantially more compute.

## Checksums

When publishing release archives, provide SHA-256 checksums for the exact
uploaded files so readers can verify downloads before extraction.
