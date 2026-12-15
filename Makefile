.PHONY: up down migrate test check eval eval-test eval-llm bench ingest

up:
	docker compose up -d db

down:
	docker compose down

migrate:
	uv run alembic upgrade head

test:
	uv run pytest

check:
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy src tests
	uv run pytest

eval eval-test eval-llm bench ingest:
	@echo "not built yet (see autopilot/tasks.json)"
	@exit 2
