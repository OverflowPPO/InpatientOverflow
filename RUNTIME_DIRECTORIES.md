# Runtime directories

The training and evaluation code uses paths relative to the repository root:

- `Data/`: training histories, simulation outputs, and resume states.
- `Model/`: TensorFlow checkpoints.
- `basis/Vsingle/`: generated single-pool value functions.
- `basis/Psingle/`: generated single-pool transition kernels.
- `logs/`: training, evaluation, and supervisor logs.
- `evaluation_results/`: standalone checkpoint-evaluation outputs.

Generated files in these directories are ignored by Git. Curated inputs and
results intended for the replication package belong in `published_results/`
or `retrained_replication/`, rather than in these runtime directories.
