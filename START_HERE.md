# Start here

This folder is the plan and the tested starting point for the build. There is no application code yet; Claude Code writes that, phase by phase.

## What is in it

| File | Use |
|---|---|
| `PRD.md` | Requirements, API, phases, exit checks |
| `CLAUDE.md` | Rules Claude Code reads at the start of every session |
| `README.md` | The public README, with results marked `TBD` until you have measured them |
| `docs/` | Architecture, eval design, labelling guide, sources, deployment, privacy, decisions |
| `db/` | Schema and key queries, already run against Postgres 16 and pgvector 1.0.0 |
| `config/`, `eval/queries.example.yaml` | Limits, board list and query formats |
| `docker-compose.yml`, `.env.example`, `.gitignore` | Local and server setup |

## Before the first session (about an hour)

1. Put this folder in a new Git repo and make the first commit.
2. Copy `.env.example` to `.env` and add your Gemini key. Use a project **without billing**.
3. In AI Studio, open the rate-limit page for that project. Put the real numbers for `gemini-3.5-flash-lite` in `config/limits.yaml`.
4. Copy Argument Cartographer into `reference/argument-cartographer/`. Git ignores that folder.
5. Create an Oracle Cloud account now, since approval and capacity can take days. Read the warning in `docs/DEPLOY.md` about VM size first.
6. Create a second, **private** GitHub repo for the eval corpus.

## First prompt

```
Read CLAUDE.md, PRD.md and docs/ARCHITECTURE.md. We are starting Phase 0.
List the exit checks, then give me a short plan with the files you will create and anything
in the docs you think is wrong or unclear. Do not write code until I approve.
```

## Prompt for each later phase

```
Phase N. Read its section in PRD.md and the docs it depends on. List the exit checks and your plan,
and wait for approval. Then build it with tests, in small commits. When done, show the evidence for
each exit check, what you are unsure about, and three questions an interviewer could ask me about
this phase.
```

Start a new session for each phase. Before merging, answer the three questions yourself without looking. If you can't, ask Claude Code to walk you through that code.

## Your jobs, not Claude Code's

| Phase | You do | Time |
|---|---|---|
| 1 | Build the company list (150-300 boards, include those hiring in India) | 3-4 h |
| 3 | Write 40 queries **before seeing any search results**, then label about 800 pairs | 8-10 h |
| 5 | Label 80-150 postings for extraction | 4-8 h |
| 6 | Write 35 more queries and label about 1,200-1,700 pairs | 8-16 h |
| 7 | Write 40 agent scenarios, label 120 explanations | 6-8 h |
| 8 | Find real users and talk to them | ongoing |

The eval is worth something in an interview only because you made these judgments. If an AI writes the labels, the main claim of the project is gone.

## When to apply

After Phase 4, about week 5 or 6. You will have a live service, an eval you wrote and a CI gate. Keep building while you apply.
