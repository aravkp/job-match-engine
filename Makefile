.PHONY: up down migrate models test check eval eval-test eval-llm bench ingest

up:
	docker compose up -d db

down:
	docker compose down

migrate:
	uv run alembic upgrade head

models:
	uv run jobmatch models fetch

ingest:
	uv run jobmatch ingest

test:
	uv run --group label pytest

check:
	uv run ruff check .
	uv run ruff format --check .
	uv run --group label mypy src tests
	uv run --group label pytest

eval eval-test eval-llm bench:
	@echo "not built yet (see autopilot/tasks.json)"
	@exit 2
