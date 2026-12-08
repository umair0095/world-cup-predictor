.PHONY: install dev test lint train download evaluate predict serve clean

install:
	pip install -e .

dev:
	pip install -e ".[dev]"

test:
	pytest tests/ -v

lint:
	ruff check src tests

train:
	wc-predictor train

download:
	wc-predictor data download

evaluate:
	wc-predictor evaluate

predict:
	wc-predictor predict-all --output predictions.json

serve:
	wc-predictor serve

clean:
	rm -rf data/raw data/processed models predictions.json .pytest_cache
