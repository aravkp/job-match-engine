---
name: run-jobmatch
description: Run the job matching service locally on made-up data, sign in, and take screenshots of its pages. Use to look at a page or check that a change works in the running app.
---
# Running the app and looking at it

    scripts/preview.sh start     # http://localhost:8010, its own Postgres in .preview/webdb, made-up postings
    scripts/preview.sh stop      # always, when you are done
    scripts/preview.sh reset     # throw the preview database away (accounts, profiles, feedback)

What it sets up: migrations, then `jobmatch dev seed --if-empty` (made-up postings from T11 onwards), then uvicorn.
There is no hot reload: run `start` again after each change. Logs are in `.preview/web.log`.
There is no Gemini key, so chat shows its "assistant is resting" fallback. That is the expected look.
`ADMIN_API_KEY` is `dev-admin-local` in the preview only; use it for `/admin/*` and `/metrics`.

## Getting past sign-in

Accounts have no email or password: signing up returns a random key once (PRD 6.7).

In the browser (from T14 onwards):
1. Open http://localhost:8010/signup.
2. Tick "I am 18 or older" and the consent box, press Create account.
3. The page shows the key once and sets the session cookie. You are now signed in. Pages that need a profile
   (recommendations, chat) need one saved at /profile first.
4. To sign in again in a fresh browser, use /signin with the key.

From the shell, before the pages exist or for API checks:

    KEY=$(curl -s -X POST localhost:8010/v1/users -H 'content-type: application/json' \
      -d '{"is_adult": true, "consent_version": "dev"}' | python3 -c 'import json,sys; print(json.load(sys.stdin)["key"])')
    curl -s localhost:8010/v1/search -H "authorization: Bearer $KEY" -H 'content-type: application/json' \
      -d '{"query": "python backend engineer", "k": 5}'

If the field names change, read `src/jobmatch/api/routes/` and update this file.

## Screenshots

Use the Playwright MCP tools, only on localhost:8010. Resize to 360x800 for phone width and 1280x800 for desktop.
Screenshots go to `.playwright-mcp/` (not committed). Open each one and look at it: layout, escaped posting text, "not
stated" values, empty states, error messages. Every page that shows made-up data should say so.
