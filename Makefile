.PHONY: help check lint format typecheck test build docs

help:
	@echo "make check      lint, types and tests: the gate CI runs"
	@echo "make lint       ruff check and format check"
	@echo "make format     format and fix what ruff can fix"
	@echo "make typecheck  mypy --strict"
	@echo "make test       pytest with coverage"
	@echo "make build      the wheel and the sdist"
	@echo "make docs       the documentation site"

check: lint typecheck test

lint:
	uv run ruff check
	uv run ruff format --check

format:
	uv run ruff format
	uv run ruff check --fix

typecheck:
	uv run mypy

test:
	uv run pytest --cov --cov-report=term-missing

build:
	uv build

docs:
	uv run --group docs zensical build --clean --strict
