# syntax=docker/dockerfile:1

FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0 \
    UV_PROJECT_ENVIRONMENT=/app/.venv

WORKDIR /app

COPY pyproject.toml uv.lock .python-version README.md ./
RUN uv sync --locked --no-dev --no-install-project

COPY src ./src
COPY config ./config
COPY alembic.ini ./
COPY db ./db
COPY bench/__init__.py ./bench/__init__.py
COPY bench/explain/__init__.py ./bench/explain/__init__.py
COPY bench/explain/capture.py ./bench/explain/capture.py
COPY bench/_common.py bench/hnsw_recall.py bench/rerank_sweep.py ./bench/

RUN uv sync --locked --no-dev \
    && /app/.venv/bin/jobmatch models fetch


FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

RUN groupadd --system --gid 10001 jobmatch \
    && useradd --system --uid 10001 --gid jobmatch --create-home --home-dir /home/jobmatch jobmatch

WORKDIR /app

COPY --from=builder --chown=jobmatch:jobmatch /app/.venv /app/.venv
COPY --from=builder --chown=jobmatch:jobmatch /app/src /app/src
COPY --from=builder --chown=jobmatch:jobmatch /app/config /app/config
COPY --from=builder --chown=jobmatch:jobmatch /app/models /app/models
COPY --from=builder --chown=jobmatch:jobmatch /app/alembic.ini /app/alembic.ini
COPY --from=builder --chown=jobmatch:jobmatch /app/db /app/db
COPY --from=builder --chown=jobmatch:jobmatch /app/bench /app/bench
COPY --from=builder --chown=jobmatch:jobmatch /app/pyproject.toml /app/pyproject.toml

USER jobmatch

EXPOSE 8000

CMD ["uvicorn", "jobmatch.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
