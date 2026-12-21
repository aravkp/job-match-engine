.PHONY: up down migrate models test check eval eval-smoke eval-test eval-gate eval-gate-smoke eval-llm bench ingest

QUERIES ?= eval/queries.yaml
QRELS ?= eval/qrels.csv
SNAPSHOT ?= eval/private/corpus.parquet
MANIFEST ?= eval/snapshot_manifest.json
EVAL_OUT ?= eval/results/retrieval_dev.json
EVAL_TEST_OUT ?= eval/results/retrieval_test.json
TEST_RUNS_LOG ?= eval/results/test_runs.jsonl
EXTRACTION_LABELS ?= eval/labels/extraction.jsonl
EXTRACTION_OUT ?= eval/results/extraction.json
SCENARIOS_DIR ?= eval/scenarios
AGENT_CACHE_DIR ?= eval/private/agent_cache
AGENT_EVAL_OUT ?= eval/results/agent_eval.json
JUDGE_LABELS ?= eval/labels/judge.jsonl
JUDGE_OUT ?= eval/results/judge.json
BENCH_N ?= 100000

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

eval:
	uv run --group label python -m eval.report --require-no-llm --split dev --queries "$(QUERIES)" --qrels "$(QRELS)" --snapshot "$(SNAPSHOT)" --manifest "$(MANIFEST)" --out "$(EVAL_OUT)"

eval-smoke:
	uv run --group label python -m eval.report --require-no-llm --smoke $(if $(SMOKE_OUT),--out "$(SMOKE_OUT)",)

eval-gate:
	uv run --group label python -m eval.gate --require-no-llm

eval-gate-smoke:
	uv run --group label python -m eval.gate --require-no-llm --smoke

eval-test:
	@if [ -z "$$(printf '%s' "$(REASON)" | tr -d '[:space:]')" ]; then \
		echo 'Error: REASON is required for `make eval-test` (e.g. make eval-test REASON="Phase 3 milestone")' >&2; \
		exit 2; \
	fi
	uv run --group label python -m eval.report --require-no-llm --split test --reason "$(REASON)" --queries "$(QUERIES)" --qrels "$(QRELS)" --snapshot "$(SNAPSHOT)" --manifest "$(MANIFEST)" --out "$(EVAL_TEST_OUT)" --test-runs-log "$(TEST_RUNS_LOG)"

eval-llm:
	uv run --group label python -m eval.extraction --labels "$(EXTRACTION_LABELS)" --snapshot "$(SNAPSHOT)" --manifest "$(MANIFEST)" --out "$(EXTRACTION_OUT)" $(if $(CACHE_ONLY),--cache-only,)
	uv run --group label python -m eval.agent_eval --scenarios "$(SCENARIOS_DIR)" --snapshot "$(SNAPSHOT)" --manifest "$(MANIFEST)" --cache-dir "$(AGENT_CACHE_DIR)" --out "$(AGENT_EVAL_OUT)" $(if $(CACHE_ONLY),--cache-only,)
	uv run --group label python -m eval.judge --labels "$(JUDGE_LABELS)" --out "$(JUDGE_OUT)" $(if $(CACHE_ONLY),--cache-only,)

bench:
	uv run python -m bench.latency --n $(BENCH_N)
