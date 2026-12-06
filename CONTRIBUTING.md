# Contributing

Issues and pull requests are welcome. A few notes so changes are easy to review.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,serve]"
bash scripts/fetch_fsdd.sh      # only needed for training/evaluation, not for the tests
pytest -q
```

The tests build a fake FSDD folder out of sine tones, so they run offline in about 30 seconds.

## Layout

- `speechrec/` is the package: data synthesis, features, augmentation, models, decoding, scoring, training, evaluation, inference and the web demo.
- `configs/` has one YAML file per experiment. Anything in a config can be overridden from the command line, e.g. `--set train.epochs=5 model.d_model=128`.
- `scripts/` has the dataset download, the full experiment run and the report/figure script.
- `results/` holds the evaluation JSON files the README tables are built from. Please regenerate them with `scripts/make_report.py` rather than editing numbers by hand.

## Adding a model

Add a class in `speechrec/models.py` that takes `(features, lengths)` and returns `(log_probs, output_lengths)`, register it in `build()`, add a shape test in `tests/test_data_models.py`, and add a config.

## Style

`ruff check speechrec tests scripts` should pass. Keep functions small and comment the parts that are not obvious from the code (padding, alignment, seeding).
