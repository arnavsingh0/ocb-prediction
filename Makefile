.PHONY: install data train evaluate lag compile all clean help

PYTHON ?= python
CONFIG ?= configs/default.yaml

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}'

install:  ## Install package in editable mode with dev dependencies
	$(PYTHON) -m pip install -e ".[dev]"

install-gpu:  ## Install with GPU support
	$(PYTHON) -m pip install -e ".[dev,gpu]"

data:  ## Run preprocessing pipeline
	$(PYTHON) -m scripts.preprocess --config $(CONFIG)

train:  ## Train all models sequentially (use SLURM for parallel)
	@for ds in dayside_north dayside_south nightside_north nightside_south global_north global_south; do \
		$(PYTHON) -m scripts.train --dataset $$ds --task both --config $(CONFIG); \
	done

evaluate:  ## Run post-training evaluation (importance, calibration, etc.)
	$(PYTHON) -m scripts.evaluate --config $(CONFIG)

lag:  ## Run lag sensitivity study
	$(PYTHON) -m scripts.lag_study --config $(CONFIG)

compile:  ## Compile all results into paper tables
	$(PYTHON) -m scripts.compile_results

all: data train evaluate lag compile  ## Run full pipeline end-to-end

clean:  ## Remove all generated outputs
	rm -rf outputs/models/* outputs/results/* outputs/figures/*
	rm -rf data/processed/*

lint:  ## Run linters
	ruff check ocb/ scripts/ tests/
	black --check ocb/ scripts/ tests/

format:  ## Auto-format code
	ruff check --fix ocb/ scripts/ tests/
	black ocb/ scripts/ tests/
	isort ocb/ scripts/ tests/

test:  ## Run tests
	$(PYTHON) -m pytest tests/ -v
