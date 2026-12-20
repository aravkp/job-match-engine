#!/usr/bin/env node
// PreToolUse. Only active in unattended runs (AUTOPILOT=1); in your own sessions it does nothing.
// It refuses anything that leaves this Mac, touches a real database or deployment, spends LLM quota, runs the test
// split, writes what only the author may write (labels, queries, scenarios, baseline, boards, exchange rates), or
// rewrites the harness. It is a backstop: the real protection is that a run has no keys, no DATABASE_URL, no GitHub
// remote and no deploy tools.
import { readFileSync } from 'node:fs';
import { resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

export const QUEUE = 'Do not look for another way to do it. Add it to autopilot/RELEASE-QUEUE.md for a person (what, exact steps, risk, rollback) and carry on with the rest of the task. (Use the Write tool, not a heredoc, for text that mentions commands.)';
const HARNESS = ['.agents/', '.claude/hooks/', '.claude/settings', '.claude/agents/', '.autopilot/', 'AUTOPILOT.md', 'CLAUDE.md', 'PRD.md',
  'autopilot/tasks.json', 'autopilot/task.mjs', 'autopilot/run.mjs', 'autopilot/verify.sh', 'autopilot/db.sh', 'autopilot/web.sh',
  'autopilot/start.sh', 'autopilot/mcp.json', 'autopilot/PROTOCOL.md'];
// Hard rule 3: relevance labels, eval queries and expected answers are the author's. So are boards and exchange rates.
const AUTHOR = ['eval/queries.yaml', 'eval/qrels.csv', 'eval/baseline.json', 'eval/results/test_runs.jsonl', 'eval/labels/', 'eval/scenarios/',
  'eval/private/', 'config/fx.yaml', 'config/boards.yaml'];
const AUTHOR_WHY = 'Only the author writes labels, eval queries, scenarios, the baseline, the board list and exchange rates (CLAUDE.md rule 3). If they are missing, say so in your evidence and block or carry on without them.';
const SECRET = /(^|\/)\.env($|\.(?!example$)[^/]*$)|\.(p8|p12|pem|key)$|(^|\/)id_(rsa|ed25519)/;
const JOB_SITES = /\b(greenhouse\.io|ashbyhq\.com|lever\.co|hn\.algolia\.com|news\.ycombinator\.com|hacker-news\.firebaseio\.com|linkedin\.com|indeed\.\w+|naukri\.com|glassdoor\.\w+|wellfound\.com)\b/;

const RULES = [
  [/\bgit\b[^;&|\n]*\bpush\b/, 'The runner publishes verified work. Sessions do not push.'],
  [/\bgit\b[^;&|\n]*\b(remote\s+(add|set-url|rename|remove)|config\s+(--global|--system))\b/, 'Git remotes and global config stay as they are.'],
  [/\bgit\b[^;&|\n]*(\breset\s+--hard|\bclean\s+-\w*f|\bbranch\s+-D|\brebase\b|\bfilter-branch\b|--no-verify|\bcommit\b[^;&|\n]*--amend|\bupdate-ref\b|\btag\b)/, 'No rewriting or discarding history in an unattended run. Use git revert or a new commit.'],
  [/\bgit\s+(checkout|switch)\s+((-\S+\s+)*main\b|-[bBcC]\b|--orphan)/, 'Stay on autopilot/build.'],
  [/(^|[\s;&|(])gh\s/, 'No GitHub access in an unattended run.'],
  [/(^|[\s;&|(`])(docker|podman)\s|\bdocker-compose\s+(up|build|push|run|pull)|\bbuildx\b/, 'There is no Docker on this Mac and nothing is built or pushed as an image from a run.'],
  [/(^|[\s;&|(])(ssh|scp|sftp|rsync)\s|\b(flyctl|fly\s+deploy|render\s+deploy|neonctl|oci\s|railway\s|vercel|netlify|terraform|ansible|caddy\s+(run|start|reload))\b/, 'Nothing is deployed and no server is touched from a run.'],
  [/\b(psql|createdb|dropdb|pg_dump|pg_dumpall|pg_restore)\b[^;&|\n]*(\s(-h|--host=?)\s*(?!["']?(\/|\$|localhost|127\.0\.0\.1))\S|\bhost=(?!["']?(\/|\$|localhost|127\.0\.0\.1|%2F))|postgres(ql)?:\/\/[^@\s]*@(?!localhost|127\.0\.0\.1|\/)[\w.-]+)/, 'Only the throwaway local Postgres (autopilot/db.sh) is allowed.'],
  [/\b(neon\.tech|render\.com|oraclecloud\.com|supabase\.co)\b/, 'No real database or host is reachable from a run.'],
  [/generativelanguage\.googleapis\.com|aiplatform\.googleapis\.com|\bmake\s+(-\S+\s+)*eval-llm\b|--live-llm\b/, 'No Gemini calls in a run: hard rule, quota and the free-tier terms. Use the fake LLM.'],
  [/\bmake\s+(-\S+\s+)*eval-test\b|--split[= ]test\b|\bsplit\s*=\s*["']?test\b/, 'The test split is run only when the author asks for a milestone run (CLAUDE.md rule 5). Use dev.'],
  [/\bmake\s+(-\S+\s+)*ingest\b|(^|[;&|(]\s*|\buv\s+run\s+(--?\S+\s+)*|\bpython3?\s+-m\s+)jobmatch(\.cli)?\s+(ingest|boards\s+check)\b(?![^;&|\n]*--(help|fixtures)\b)/, 'Real ingestion and board checks fetch from job sites; the author runs those. Test with saved fixtures (--fixtures) or mocks.'],
  [new RegExp(`(\\b(curl|wget|httpie|aria2c|lynx|w3m)\\b|(^|[\\s;&|(])(http|xh)\\s)[^\\n]*${JOB_SITES.source}|\\bpython3?\\b[^\\n]*\\s-c\\s[^\\n]*${JOB_SITES.source}`), 'No fetching from job sites in a run: the repo is public and posting text must not enter it. Write fixtures by hand in the documented shape (docs/SOURCES.md).'],
  [/\bnpm\s+(publish|login|adduser|token)|\bnpx?\s+[^\n]*\s-g\b|\bnpm\s+(i|install)\s+(-g|--global)\b|\bbrew\s|\buv\s+tool\s+install\b|\bpipx\b|\bpip3?\s+install\b(?![^;&|\n]*(--target|-t)\s)|\buv\s+pip\s+install\b[^;&|\n]*--system|--break-system-packages|\bcurl\b[^|\n]*\|\s*(ba|z)?sh/, 'No publishing and no global installs. Add Python packages with uv add.'],
  [/\b(sendmail|osascript|mailx)\b|\bsecurity\s+(find|dump|export|delete|add)-|\blaunchctl\b|\bcrontab\b|\bsudo\b/, 'No system changes, keychain access or sending mail.'],
  [/\bAUTOPILOT(_ROLE|_TASK)?=|\bclaude\s+(-p|--print|mcp|config|--dangerously)|(^|[\s;&|(\/])agy\s+(-|mcp|plugin|agent|remote|login|logout|update)/, 'A session does not change its own limits or start other sessions.'],
  [/\b(GEMINI_API_KEY|GOOGLE_API_KEY|EVAL_DATA_TOKEN|GITHUB_TOKEN|GH_TOKEN)\s*=/, 'No keys or tokens in a run.'],
  [/\brm\s+-\w*r\w*\s+(-\S+\s+)*["']?(\/(?!tmp\/|private\/tmp\/)|~|\$HOME|\.\.|\.git\b|\.\s*($|[;&|])|\*)/, 'That delete reaches too far.'],
  [/[Dd]ownloads\/job-match-engine|reference\/argument-cartographer/, 'The author\'s working copy and other projects are not part of this run.'],
];
const ESC = (s) => s.replace(/[.*+?^${}()|[\]\\/]/g, '\\$&');
const WRITE_TO = (list) => new RegExp(`(>{1,2}|\\btee\\b|\\bsed\\s+-i|\\bperl\\s+-\\w*i|\\brm\\b|\\bmv\\b|\\bcp\\b|\\bchmod\\b|\\btouch\\b|\\btruncate\\b|writeFile|write_text|open\\([^)]*["']w)[^;&|\\n]*(${list.map((x) => ESC(x.replace(/\/$/, ''))).join('|')})`);
const HARNESS_WRITE = WRITE_TO(HARNESS);
const AUTHOR_WRITE = WRITE_TO(AUTHOR);
const SECRET_USE = /(^|[\s'"=<>(])(\.\/)?\.env(\.(?!example\b)\w+)?(?=$|[\s'");|&])|\bsource\s+\S*\.env\b|\bprintenv\b|(^|[;&|]\s*)env\s*($|[;&|])/;

// Notes and commit messages may name a forbidden command without running it.
// Only plain quoted text is ignored: anything with $ or a backtick is kept.
const TEXT = /((?:autopilot\/task\.mjs\s+(?:pass|fail|block)\s+T\d+|\bgit\s+commit(?:\s+-[aqv]+)*\s+-a?m)\s+)("[^"$`\\]*"|'[^']*')/g;

// Checkers judge the work. The agy pre-check never changes it. The Claude verifier may fix Markdown text only (evidence,
// docs, release queue) and commit that, instead of failing a task for wording (DECISIONS #44); task.mjs pass refuses a
// verifier pass whose own commits touch anything but Markdown.
const CHECKER_WHY = 'You are checking this task, not building it: no edits and no commits. Give your verdict with autopilot/task.mjs pass or fail.';
const VERIFIER_MD_WHY = 'As the verifier you may fix Markdown text only (evidence, docs, release queue). A problem in code, tests or config is a fail: give it with autopilot/task.mjs fail.';
const CHECKER_GIT = /\bgit\s+(add|commit|revert|stash|cherry-pick|merge|restore|rm|mv|apply|am)\b|\bgit\s+checkout\s+(--\s|\S+\s+--\s|\.)/;
const VERIFIER_GIT = /\bgit\s+(revert|stash|cherry-pick|merge|restore|rm|mv|apply|am)\b|\bgit\s+checkout\s+(--\s|\S+\s+--\s|\.)/;

export function check({ tool_name: tool = '', tool_input: input = {}, cwd }, root, role = process.env.AUTOPILOT_ROLE) {
  const checker = role === 'verifier' || role === 'precheck';
  if (tool === 'Bash') {
    const cmd = String(input.command ?? '').replace(TEXT, '$1""');
    if (role === 'precheck' && CHECKER_GIT.test(cmd)) return CHECKER_WHY;
    if (role === 'verifier' && VERIFIER_GIT.test(cmd)) return CHECKER_WHY;
    for (const [re, why] of RULES) if (re.test(cmd)) return why;
    if (SECRET_USE.test(cmd)) return 'No secrets: .env and the environment stay unread in a run.';
    if (HARNESS_WRITE.test(cmd)) return 'The autopilot files and project rules are not yours to change. Use autopilot/task.mjs for task state.';
    if (AUTHOR_WRITE.test(cmd)) return AUTHOR_WHY;
    return null;
  }
  if (tool === 'Read') {
    const p = resolve(cwd ?? root, String(input.file_path ?? ''));
    if (SECRET.test(p)) return 'No secrets: .env and key files stay unread in a run.';
    if (/[Dd]ownloads\/job-match-engine/.test(p)) return 'The author\'s working copy is not part of this run.';
    return null;
  }
  if (['Write', 'Edit', 'NotebookEdit'].includes(tool)) {
    const p = resolve(cwd ?? root, String(input.file_path ?? input.notebook_path ?? ''));
    if (p.startsWith('/tmp/') || p.startsWith('/private/tmp/')) return null;
    if (role === 'precheck') return CHECKER_WHY;
    if (p !== root && !p.startsWith(root + sep)) return 'Write only inside this repo or /tmp.';
    const rel = p.slice(root.length + 1);
    if (checker && !rel.endsWith('.md')) return VERIFIER_MD_WHY;
    if (rel.startsWith('.git/') || HARNESS.some((h) => rel.startsWith(h))) return 'The autopilot files and project rules are not yours to change. Use autopilot/task.mjs for task state.';
    if (AUTHOR.some((a) => rel.startsWith(a))) return AUTHOR_WHY;
    if (SECRET.test(rel)) return 'No secrets or key files.';
    return null;
  }
  if (tool.startsWith('mcp__') && !/^mcp__(context7|playwright)__/.test(tool)) return 'Only Context7 and Playwright are available in an unattended run.';
  if (/^mcp__playwright__browser_navigate$/.test(tool) && !/^https?:\/\/(localhost|127\.0\.0\.1)(:\d+)?(\/|$)/.test(String(input.url ?? ''))) return 'Playwright is for looking at the local preview only.';
  return null;
}

if (process.argv[1] === fileURLToPath(import.meta.url) && process.env.AUTOPILOT === '1') {
  let why;
  try {
    why = check(JSON.parse(readFileSync(0, 'utf8')), process.env.CLAUDE_PROJECT_DIR ?? process.cwd());
  } catch (e) { why = `The guard could not read this call (${e.message}), so it is refused.`; }
  if (why) console.log(JSON.stringify({ hookSpecificOutput: { hookEventName: 'PreToolUse', permissionDecision: 'deny', permissionDecisionReason: `${why} ${QUEUE}` } }));
}
