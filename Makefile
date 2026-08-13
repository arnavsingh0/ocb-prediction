.PHONY: install data preprocess-stats train train-fast train-ar train-b2i train-quantile plots plots-extra plots-all plots-piml evaluate lag compile all clean help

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

train-fast:  ## Run fast (Ridge/Lasso/RF/XGB) training with configs/fast.yaml
	@for ds in dayside_north dayside_south nightside_north nightside_south global_north global_south; do \
		$(PYTHON) -m scripts.train --dataset $$ds --task both --only fast --config configs/fast.yaml; \
	done

train-ar:  ## Run AR-OCB autoregressive variant
	@for ds in dayside_north dayside_south nightside_north nightside_south global_north global_south; do \
		$(PYTHON) -m scripts.train_ar_ocb --dataset $$ds --config configs/fast.yaml; \
	done

train-b2i:  ## Run b2i-prior variant
	@for ds in dayside_north dayside_south nightside_north nightside_south global_north global_south; do \
		$(PYTHON) -m scripts.train_b2i_model --dataset $$ds --config configs/fast.yaml; \
	done

train-quantile:  ## Run quantile-regression variant (p10/p50/p90)
	@for ds in dayside_north dayside_south nightside_north nightside_south global_north global_south; do \
		$(PYTHON) -m scripts.train_quantile --dataset $$ds --config configs/fast.yaml; \
	done

preprocess-stats:  ## Print the human-readable preprocessing stats markdown
	@cat data/processed/preprocessing_stats.md 2>/dev/null || echo "Run 'make data' first."

plots:  ## Build thesis figures (requires merged result tables)
	$(PYTHON) -m scripts.compile_results
	$(PYTHON) -m scripts.make_plots --config $(CONFIG)

plots-extra:  ## Build headline thesis-only diagnostic figures (sector RMSE bar, SHAP panels)
	$(PYTHON) -m scripts.plot_sector_rmse_bar
	$(PYTHON) -m scripts.plot_feature_importance

plots-piml:  ## Build physics-informed diagnostic figures (polar obs-vs-model, OCB-vs-activity, smoothness, PIML ablation)
	$(PYTHON) -m scripts.plot_polar_obs_vs_models || true
	$(PYTHON) -m scripts.plot_mlat_vs_activity || true
	$(PYTHON) -m scripts.plot_smoothness_diagnostic || true
	$(PYTHON) -m scripts.plot_piml_ablation || true

plots-all: plots plots-extra plots-piml  ## Build every thesis figure end-to-end

all: data train evaluate lag compile plots-all  ## Run full pipeline end-to-end

clean:  ## Remove processed data, trained models, and prediction dumps
	rm -rf outputs/models/* data/processed/*
	rm -f outputs/results/*predictions*

lint:  ## Run linters
	ruff check ocb/ scripts/ tests/
	black --check ocb/ scripts/ tests/

format:  ## Auto-format code
	ruff check --fix ocb/ scripts/ tests/
	black ocb/ scripts/ tests/
	isort ocb/ scripts/ tests/

test:  ## Run tests
	$(PYTHON) -m pytest tests/ -v
