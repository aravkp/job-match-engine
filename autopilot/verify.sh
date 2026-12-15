#!/bin/bash
# The gate every task has to pass. Run it on a committed tree: a pass is
# recorded against that exact tree and stops counting as soon as it changes.
# It is `make check` plus migrations, the smoke eval and the hard rules in CLAUDE.md that a script can see.
cd "$(dirname "$0")/.." || exit 1
mkdir -p .autopilot
fail() { echo "FAILED: $1"; exit 1; }
export UV_NO_PROGRESS=1 NO_COLOR=1
# Sessions and the gate never see real keys or a real database.
unset GEMINI_API_KEY GOOGLE_API_KEY EVAL_DATA_TOKEN DATABASE_URL

[ -f pyproject.toml ] || fail "no pyproject.toml yet (T01 creates it)"
[ -f uv.lock ] || fail "no uv.lock: run uv lock and commit it"

echo "== files that must never be tracked (this repo is public)"
bad=$(git ls-files | grep -E '(^|/)\.env$|(^|/)\.env\.[^e]|\.parquet$|\.onnx$|^eval/private/|^models/|^data/|^reference/')
[ -z "$bad" ] || fail "tracked files that must stay out of git: $bad"
big=$(git ls-files -z | xargs -0 -I{} sh -c 'f="{}"; [ -f "$f" ] && [ $(wc -c < "$f") -gt 2000000 ] && echo "$f"' 2>/dev/null)
[ -z "$big" ] || fail "tracked files over 2 MB: $big"

echo "== hard rules a script can see"
for d in src/jobmatch/search src/jobmatch/profile src/jobmatch/embed; do
  [ -d "$d" ] || continue
  hit=$(grep -rnE "jobmatch\.llm|jobmatch\.agent|google\.genai|from google import genai" "$d")
  [ -z "$hit" ] || fail "rule 1, no LLM in search, ranking or recommendations: $hit"
done
if [ -d src ]; then
  hit=$(grep -rnE "gemini-[0-9]|gemma-?[0-9]|bge-(small|base|large|reranker)|MiniLM|ms-marco|EmbeddingGemma" src)
  [ -z "$hit" ] || fail "rule 7, model names belong in config/limits.yaml, not code: $hit"
fi

echo "== dependencies";  uv sync --locked --all-groups --quiet || fail "uv sync --locked (is uv.lock up to date?)"
echo "== lint";          uv run ruff check . && uv run ruff format --check . || fail "ruff"
echo "== types";         uv run mypy src tests || fail "mypy"

D=$(mktemp -d /tmp/jmv.XXXXXX)
trap 'autopilot/db.sh down "$D"; rm -rf "$D"' EXIT
DATABASE_URL=$(autopilot/db.sh up "$D") || fail "could not start the throwaway Postgres"
export DATABASE_URL JOBMATCH_REQUIRE_DB=1

if [ -f alembic.ini ]; then
  echo "== migrations: up, down, up"
  { uv run alembic upgrade head && uv run alembic downgrade base && uv run alembic upgrade head; } > .autopilot/migrate.log 2>&1 \
    || { tail -40 .autopilot/migrate.log; fail "migrations"; }
fi

echo "== tests"
uv run pytest -q -p no:cacheprovider > .autopilot/pytest.log 2>&1 || { tail -80 .autopilot/pytest.log; fail "pytest"; }
tail -1 .autopilot/pytest.log
grep -qE "[0-9]+ passed" .autopilot/pytest.log || fail "pytest ran no tests"

if grep -qE "^eval-smoke:" Makefile 2>/dev/null; then
  echo "== eval smoke (made-up corpus, no network, no LLM)"
  make -s eval-smoke > .autopilot/eval-smoke.log 2>&1 || { tail -40 .autopilot/eval-smoke.log; fail "make eval-smoke"; }
  tail -5 .autopilot/eval-smoke.log
fi

if [ -z "$(git status --porcelain)" ]; then
  git rev-parse 'HEAD^{tree}' > .autopilot/verified-tree
  echo "ALL CHECKS PASSED, recorded for $(git rev-parse --short HEAD)"
else
  git status --short | head -20
  echo "ALL CHECKS PASSED, but the tree has uncommitted changes (above), so nothing was recorded. Commit or ignore them and run again."
fi
