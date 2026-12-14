# Reproduction and verification

Use an arm64 macOS host with supported Metal and IORegistry telemetry to repeat the hardware benchmark. The original and follow-up share `requirements.lock` and the pinned worker. Use a separate Python 3.13 venv for compatibility checks. PyArrow 26.0.1 reads the pinned Parquet files on the tested host. Obtain pinned model and dataset assets with `experiments/fetch_assets.py` and provision the `macmon` version listed in the root README. A new run should not be assumed to reproduce timing or bits exactly.

From the archive root, activate the environment and run:

```sh
python -m unittest discover -s tests -q
python research/audit_runs.py results/raw/core_ac
python -m experiments.analyze --out results/processed/v2/confirmatory
python -m experiments.enhanced_statistics
python -m research.enhancement_audit
python -m experiments.analyze --raw results/raw/sequence_pilot_256 --out results/processed/v2/sequence_pilot
python -m experiments.analyze_sequence
python -m experiments.plot_enhancement
```

For a new sequence bench, use a separate extracted checkout or an alternative raw root containing the original `core_ac` cohort, then run `python -m experiments.run_sequence` on external power. The dispatcher enforces the stored order, resumes only missing compatible cells, and keeps earlier attempts. For in-progress verification, run `python -m experiments.analyze_sequence --allow-partial --out .cache/sequence-preview`. The official config, selection IDs, tokenizer and checkpoint revisions, timestamps, logits, losses and memory/energy diagnostics are preserved in the archive. The public copies sanitize local paths in process logs while the workspace retains the source records. The source archive excludes venvs, weights, review text and internal coordination messages.
