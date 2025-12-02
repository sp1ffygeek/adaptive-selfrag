.PHONY: install install-dev test lint format clean docs serve-docs help

# Default target
.DEFAULT_GOAL := help

# Python interpreter
PYTHON := python3

# Package name
PACKAGE := adaptive_selfrag

help:
	@echo "Adaptive Self-RAG - Available commands:"
	@echo ""
	@echo "  install      Install package in production mode"
	@echo "  install-dev  Install package in development mode with dev dependencies"
	@echo "  test         Run tests with pytest"
	@echo "  lint         Run linters (ruff, mypy)"
	@echo "  format       Format code with black and ruff"
	@echo "  clean        Remove build artifacts"
	@echo "  docs         Build documentation"
	@echo "  serve-docs   Serve documentation locally"
	@echo ""

install:
	$(PYTHON) -m pip install .

install-dev:
	$(PYTHON) -m pip install -e ".[dev]"

test:
	$(PYTHON) -m pytest tests/ -v --cov=src/$(PACKAGE)

lint:
	$(PYTHON) -m ruff check src/$(PACKAGE) tests/
	$(PYTHON) -m mypy src/$(PACKAGE)

format:
	$(PYTHON) -m black src/$(PACKAGE) tests/
	$(PYTHON) -m ruff check --fix src/$(PACKAGE) tests/

clean:
	rm -rf build/
	rm -rf dist/
	rm -rf *.egg-info/
	rm -rf .pytest_cache/
	rm -rf .mypy_cache/
	rm -rf .ruff_cache/
	rm -rf htmlcov/
	rm -rf .coverage
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete

docs:
	cd docs && mkdocs build

serve-docs:
	cd docs && mkdocs serve

# Training commands
collect:
	$(PYTHON) -m adaptive_selfrag.main collect --queries data/raw/sample_queries.jsonl --output data/processed/training_data.jsonl

train:
	$(PYTHON) -m adaptive_selfrag.main train --data data/processed/training_data.jsonl --output models/final/

evaluate:
	$(PYTHON) -m adaptive_selfrag.main evaluate --model models/final/best_model.pt --test-data data/raw/test.jsonl

demo:
	$(PYTHON) -m adaptive_selfrag.main demo --model models/final/best_model.pt
