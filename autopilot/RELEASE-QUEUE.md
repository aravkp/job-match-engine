# Release queue

Finished work that a person has to switch on. Nothing here is applied automatically. Each step gives what it is, the
exact command or click-path, the risk and the rollback. Sessions add steps at the end, saying where each belongs in
the order. T39 tidies everything into one ordered list.

## Facts every step relies on

- All code for this project lives in this repo: app, worker, migrations, Dockerfile, Caddyfile, CI workflows, backup
  and deploy scripts. There is no other place to change them.
- Before changing anything that is deployed (the server's `.env`, Caddy, compose, cron, backups), read what is running
  there first and compare it with this repo.
- The repo is public. Keys, `.env`, the eval corpus, backups and posting text never go into it.
- Runs had no Gemini key and no real database. Everything LLM-side was tested only against the fake model.

---
