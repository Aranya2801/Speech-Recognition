.PHONY: install data test lint train eval report experiments serve clean

install:
	pip install -e ".[dev,serve]"

data:
	bash scripts/fetch_fsdd.sh

test:
	pytest -q

lint:
	ruff check speechrec tests scripts

# make train CONFIG=configs/bigru_mct.yaml
CONFIG ?= configs/bigru_mct.yaml
train: data
	python -m speechrec.train $(CONFIG)

# make eval RUN=bigru_mct
RUN ?= bigru_mct
eval:
	python -m speechrec.evaluate runs/$(RUN)/best.pt

report:
	python scripts/make_report.py

experiments:
	bash scripts/run_experiments.sh

serve:
	python -m speechrec.serve --checkpoint checkpoints/conformer_mct.pt

clean:
	rm -rf runs .pytest_cache .ruff_cache
	find . -type d -name __pycache__ -exec rm -rf {} +
