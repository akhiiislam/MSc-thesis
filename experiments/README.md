# Experiment records

Use this directory for the small, reviewable outputs you want in GitHub: a run's `metrics.json`, its immutable split manifest, and a short note describing the Kaggle version and dataset input.

MLflow's local backend is deliberately excluded (`experiments/mlruns/`): it is redundant with those exported reports and grows quickly. Model checkpoints are also excluded by the repository root `.gitignore`.

For every Kaggle run, use a unique output directory such as `/kaggle/working/pulmoxnet-v001`, save the notebook version, then copy `metrics.json` and the corresponding `split_manifest.csv` into a dated directory here before committing them. Each report records its Git revision and manifest SHA-256 so the result remains traceable.
