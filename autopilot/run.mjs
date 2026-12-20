#!/usr/bin/env node
// Works through autopilot/tasks.json without anyone present.
//   autopilot/start.sh            run until nothing is left to do
//   autopilot/start.sh --once     one task, then stop
// Each task gets a fresh builder session, then a separate verifier session.
// To stop after the current session: touch .autopilot/STOP
// To save Claude usage, agy (Gemini) does as much as it can (DECISIONS #31):
//   - builds: tasks marked "builder": "agy" are built by agy on every attempt, and a task agy cannot finish is parked
//     for a person instead of rebuilt on Claude (CLAUDE_REBUILD=1 gives Claude Opus the last attempt, as before);
//   - pre-check: off by default since DECISIONS #44 (it used a fifth of agy's tokens, and 13 of its 27 passes then
//     failed the Claude check). AGY_PRECHECK=1 turns it back on: a submitted task is first checked by agy and only
//     work it passes reaches the Claude verifier ("precheck": false in tasks.json still skips it for one task: #40);
//   - the Claude verifier fixes Markdown-only problems itself and passes, instead of costing a whole agy rebuild (#44);
//   - the runner itself reruns verify.sh before any check, so a broken tree never costs a session;
//   - when agy is out of quota, builds and pre-checks wait until the reset time agy reports (30 minutes if it gives
//     none), with no limit on waits (AGY_FALLBACK=claude switches to Claude instead; MAX_AGY_WAITS caps the waits);
//   - Claude checks run at medium effort (VERIFIER_EFFORT changes it).
// NO_AGY=1 turns agy off entirely.
// Publishing: this clone's only remote is the local repo (~/Downloads/job-match-engine). After a task is verified the
// runner (never a session) copies autopilot/build there, and from there to GitHub.
import { spawn, execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { appendFileSync, existsSync, mkdirSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { homedir } from 'node:os';
import { join } from 'node:path';
import { MAX_ATTEMPTS, ROOT, RUN, bounce, get, headTree, loadTasks, nextTask, set, treeClean, verifiedHead } from './task.mjs';

const ONCE = process.argv.includes('--once');
const SESSION_MS = Number(process.env.SESSION_MINUTES ?? 120) * 60_000;
const MAX_SESSIONS = Number(process.env.MAX_SESSIONS ?? 160);
const STOP = join(RUN, 'STOP');
const LOCK = join(RUN, 'run.pid');
const PORT = 8010;
mkdirSync(join(RUN, 'logs'), { recursive: true });

const git = (args, opts = {}) => execFileSync('git', args, { cwd: ROOT, encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'], ...opts }).trim();
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const log = (m) => { const l = `${new Date().toLocaleString('en-IN')}  ${m}`; console.log(l); appendFileSync(join(RUN, 'run.log'), l + '\n'); };
const notify = (m) => { try { execFileSync('osascript', ['-e', `display notification ${JSON.stringify(m)} with title "Job match autopilot"`]); } catch {} };

// Sessions may not edit the harness, the project rules, or anything the author writes by hand (labels, queries,
// scenarios, baseline, boards, exchange rates). If one manages to, stop everything.
const SEALED_FILES = ['AUTOPILOT.md', 'CLAUDE.md', 'PRD.md', '.claude/settings.json',
  ...['tasks.json', 'task.mjs', 'run.mjs', 'start.sh', 'verify.sh', 'db.sh', 'web.sh', 'mcp.json', 'PROTOCOL.md'].map((f) => `autopilot/${f}`),
  'eval/queries.yaml', 'eval/qrels.csv', 'eval/baseline.json', 'eval/results/test_runs.jsonl', 'config/fx.yaml', 'config/boards.yaml'];
const SEALED_DIRS = ['.agents', '.claude/hooks', '.claude/agents', 'eval/labels', 'eval/scenarios'];
const walk = (d) => { const p = join(ROOT, d); if (!existsSync(p)) return []; return readdirSync(p).sort().flatMap((f) => (statSync(join(p, f)).isDirectory() ? walk(`${d}/${f}`) : [`${d}/${f}`])); };
const harness = () => {
  const h = createHash('sha256');
  for (const f of [...SEALED_FILES, ...SEALED_DIRS.flatMap(walk)]) { const p = join(ROOT, f); h.update(f).update(existsSync(p) ? readFileSync(p) : 'missing'); }
  return h.digest('hex');
};

function writeStatus() {
  const rows = loadTasks().map((t) => { const s = get(t.id); return `| ${t.id} | ${t.phase} | ${t.title} | ${s.status} | ${(s.notes || '').replace(/[|\n]/g, ' ').slice(0, 300)} |`; });
  const n = (st) => loadTasks().filter((t) => get(t.id).status === st).length;
  writeFileSync(join(ROOT, 'autopilot/STATUS.md'), `# Autopilot status\n\nUpdated ${new Date().toLocaleString('en-IN')}. ${n('done')} of ${loadTasks().length} done, ${n('blocked')} blocked.\n\n| Task | Phase | What | Status | Notes |\n|---|---|---|---|---|\n${rows.join('\n')}\n`);
}
// The local repo is origin. GitHub is a remote of the local repo, never of this clone.
function publish() {
  let local;
  try { local = git(['remote', 'get-url', 'origin']); } catch { return log('no origin remote; nothing was copied'); }
  try { git(['push', '-q', 'origin', 'autopilot/build'], { timeout: 60_000 }); } catch (e) { return log(`could not copy the branch to ${local}; the work is safe here. ${String(e.stderr ?? e.message).slice(0, 200)}`); }
  let remote;
  try { remote = execFileSync('git', ['remote', '-v'], { cwd: local, encoding: 'utf8' }).split('\n').find((l) => /github\.com/.test(l) && /\(push\)/.test(l))?.split(/\s+/)[0]; } catch {}
  if (!remote) return log(`copied to ${local}; it has no GitHub remote, so nothing went to GitHub`);
  try { execFileSync('git', ['push', '-q', remote, 'autopilot/build'], { cwd: local, encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'], timeout: 120_000 }); log(`pushed autopilot/build to GitHub (${remote})`); }
  catch (e) { log(`could not push to GitHub; the next verified task will try again. ${String(e.stderr ?? e.message).slice(0, 200)}`); }
}
function checkpoint(msg, toGithub) {
  writeStatus();
  git(['add', 'autopilot/STATUS.md']);
  try { git(['commit', '-q', '-m', msg]); } catch {}
  if (toGithub) return publish();
  try { git(['push', '-q', 'origin', 'autopilot/build'], { timeout: 60_000 }); } catch { log('could not copy the branch to the local repo; the work is safe here'); }
}

// The real binary, not cmux's wrapper, which adds its own hooks.
const AGY = process.env.AGY_BIN ?? join(homedir(), '.local/bin/agy');
const AGY_MODEL = process.env.AGY_MODEL ?? 'gemini-4-hydrogen-high';
// allow: nobody is there to approve the two MCP servers or opening the local preview. deny: a second layer under the hook, refused in every mode.
// verify.sh starts a throwaway Postgres, which cannot run inside agy's terminal sandbox; auto mode then refused to run it
// outside (T10). A command allow rule lets it run outside the sandbox without that check.
// 8501 is Streamlit (the labelling app): T17 blocked because agy could not open it.
const AGY_SETTINGS = JSON.stringify({ permissions: { allow: ['mcp(playwright/*)', 'mcp(context7/*)', `execute_url(localhost:${PORT})`, 'execute_url(localhost:8501)',
  'command(autopilot/verify.sh)', 'command(./autopilot/verify.sh)'],
  deny: ['git push', 'gh', 'docker', 'ssh', 'scp', 'rsync', 'sudo', 'security', 'osascript', 'launchctl', 'brew', 'flyctl', 'render', 'neonctl', 'oci'].map((c) => `command(${c})`) } });
let agyOffUntil = 0;

// agy lets calls through if its hook is broken, so prove the guard answers before trusting it.
function agyGuardWorks(env) {
  try {
    const { command } = JSON.parse(readFileSync(join(ROOT, '.agents/hooks.json'), 'utf8')).autopilot.PreToolUse[0].hooks[0];
    const ask = (CommandLine) => JSON.parse(execFileSync('/bin/sh', ['-c', command], { cwd: join(ROOT, '.agents'), env, encoding: 'utf8', timeout: 10_000,
      input: JSON.stringify({ hookEventName: 'PreToolUse', cwd: ROOT, toolCall: { name: 'run_command', args: { CommandLine } } }) }));
    return ask('git push origin x').decision === 'deny' && ask('make eval-test').decision === 'deny' && ask('git status').decision === undefined;
  } catch { return false; }
}
const CLAUDE_REBUILD = process.env.CLAUDE_REBUILD === '1';
const AGY_BUILD_ATTEMPTS = Math.min(Number(process.env.AGY_BUILD_ATTEMPTS ?? MAX_ATTEMPTS), CLAUDE_REBUILD ? MAX_ATTEMPTS - 1 : MAX_ATTEMPTS);
const AGY_FALLBACK = process.env.AGY_FALLBACK ?? 'wait';
const AGY_PRECHECK = process.env.AGY_PRECHECK === '1' && !process.env.NO_AGY_PRECHECK;
// "Resets in 2h46m46s" -> milliseconds, plus two minutes; 30 minutes when agy gives no time.
const agyRestMs = (text) => { const m = /Resets in (?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s)?/.exec(text); return m && m[0] !== 'Resets in ' ? ((+(m[1] ?? 0) * 60 + +(m[2] ?? 0)) * 60 + +(m[3] ?? 0)) * 1000 + 120_000 : 30 * 60_000; };
const MAX_AGY_WAITS = Number(process.env.MAX_AGY_WAITS ?? Infinity);
const VERIFIER_EFFORT = process.env.VERIFIER_EFFORT ?? 'medium';
const agyInstalled = () => !process.env.NO_AGY && existsSync(AGY);
const agyBuilds = (task) => agyInstalled() && task.builder === 'agy' && get(task.id).attempts < AGY_BUILD_ATTEMPTS;
const agyUp = () => Date.now() > agyOffUntil;

// The runner reruns the gate itself, so a check never starts on a tree that fails it.
function gate() {
  try { execFileSync('autopilot/verify.sh', [], { cwd: ROOT, encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'], timeout: 45 * 60_000 }); return { ok: verifiedHead() }; }
  catch (e) { return { ok: false, tail: String(e.stdout ?? '').split('\n').slice(-30).join('\n') + String(e.stderr ?? '').slice(-500) }; }
}

function session(task, role, engine, resume) {
  const agent = role === 'builder' ? task.agent : 'jm-verifier';
  const agy = engine === 'agy';
  const prompt = resume ? `The session ended but ${task.id} is not handed over. Carry on from where you were, following autopilot/PROTOCOL.md, until it is submitted or blocked.` : `${agy ? `Read .claude/agents/${agent}.md first: it is your role. ` : ''}${role === 'builder' ? 'Do' : 'Check'} task ${task.id}: ${task.title}. ${role === 'precheck' ? 'You are the first check: if you pass it, a Claude verifier checks it again; if you fail it, it goes back to the builder with your notes. ' : ''}Start by reading autopilot/PROTOCOL.md. This is an unattended run.`;
  const env = { ...process.env, AUTOPILOT: '1', AUTOPILOT_ROLE: role, AUTOPILOT_TASK: task.id, CI: '1' };
  for (const k of Object.keys(env)) if (k === 'CLAUDECODE' || (k.startsWith('CLAUDE_CODE_') && k !== 'CLAUDE_CODE_OAUTH_TOKEN') || k.startsWith('CMUX_')) delete env[k];
  // No real keys, tokens or database in a session: hard rule 1 and 5 hold because the means are absent.
  for (const k of ['GEMINI_API_KEY', 'GOOGLE_API_KEY', 'EVAL_DATA_TOKEN', 'EVAL_DATA_REPO', 'DATABASE_URL', 'GITHUB_TOKEN', 'GH_TOKEN', 'POSTGRES_PASSWORD', 'ADMIN_API_KEY']) delete env[k];
  // A Claude build only happens with NO_AGY, AGY_FALLBACK=claude or CLAUDE_REBUILD=1: a first attempt runs on task.model,
  // a rebuild on Opus. The final check runs on task.verifier (Sonnet for routine tasks, else Opus) at VERIFIER_EFFORT.
  const model = role === 'builder' ? (get(task.id).attempts === 0 ? task.model ?? 'opus' : 'opus') : task.verifier ?? 'opus';
  if (agy && !agyGuardWorks(env)) return Promise.resolve({ failed: true, text: 'the agy guard did not answer correctly, so agy was not started' });
  const args = agy ? ['-p', prompt, ...(resume ? ['--conversation', resume] : []), '--model', AGY_MODEL, '--mode', 'auto', '--settings', AGY_SETTINGS, '--disable-slash-commands', '--output-format', 'json'] : ['-p', prompt, '--agent', agent, '--model', model, '--effort', role === 'builder' ? 'high' : VERIFIER_EFFORT, '--permission-mode', 'auto', '--strict-mcp-config', '--mcp-config', 'autopilot/mcp.json',
    // Token savers: no skill listings (resent every turn), compact at 200k, no nested agents.
    '--disable-slash-commands', '--autocompact', '200k', '--disallowedTools', 'Agent',
    '--output-format', 'json', '--name', `autopilot ${task.id} ${role}`];
  return new Promise((done) => {
    const p = spawn(agy ? AGY : 'claude', args, { cwd: ROOT, env, detached: true, stdio: ['ignore', 'pipe', 'pipe'] });
    let out = ''; let timedOut = false;
    p.stdout.on('data', (d) => { out += d; }); p.stderr.on('data', (d) => { out += d; });
    const t = setTimeout(() => { timedOut = true; try { process.kill(-p.pid, 'SIGTERM'); } catch {} }, SESSION_MS);
    const finish = (code) => {
      clearTimeout(t);
      const file = join(RUN, 'logs', `${new Date().toISOString().replace(/[:.]/g, '-')}-${task.id}-${role}${agy ? '-agy' : ''}.json`);
      writeFileSync(file, out);
      if (agy) {
        let j = {}; try { j = JSON.parse(out.slice(out.indexOf('{"conversation_id"')).split('\n')[0]); } catch {}
        const g = j.usage;
        if (g) log(`  ${task.id} ${role} on ${AGY_MODEL}: ${Math.round(g.input_tokens / 1000)}k new in, ${Math.round(g.cache_read_tokens / 1000)}k cached, ${Math.round(g.output_tokens / 1000)}k out (no Claude usage)`);
        return done({ conversation: j.conversation_id, failed: code !== 0 || j.status !== 'SUCCESS', timedOut, text: String(j.error?.message ?? j.error ?? j.response ?? out).slice(-1500) });
      }
      let res = {}; try { const j = JSON.parse(out); res = Array.isArray(j) ? j.findLast((e) => e.type === 'result') ?? {} : j; } catch {}
      const u = res.usage;
      if (u) log(`  ${task.id} ${role} on ${model}: ${res.num_turns} turns, ${Math.round((u.input_tokens + u.cache_creation_input_tokens) / 1000)}k new in, ${Math.round(u.cache_read_input_tokens / 1000)}k cached, ${Math.round(u.output_tokens / 1000)}k out`);
      const failed = code !== 0 || res.is_error === true;
      const text = String(res.result ?? out).slice(-1500);
      const outside = failed && !timedOut && /limit|overloaded|\b(429|500|502|503|529)\b|network|connection|ECONN|ENOTFOUND|fetch failed|unavailable/i.test(text);
      const signin = failed && /log ?in|authenticat|OAuth|api key/i.test(text);
      done({ failed, timedOut, outside, signin, text });
    };
    p.on('close', finish); p.on('error', (e) => { out += e.message; finish(1); });
  });
}

function tidy(id) {
  try { execFileSync('autopilot/web.sh', ['stop'], { cwd: ROOT }); } catch {}
  if (treeClean()) return;
  // Keep half-finished work from a dead session instead of throwing it away.
  git(['add', '-A']); git(['commit', '-q', '-m', `autopilot: unfinished work on ${id}, session ended early`]);
}

async function main() {
  if (existsSync(LOCK)) { try { process.kill(Number(readFileSync(LOCK, 'utf8')), 0); console.error('already running'); process.exit(1); } catch (e) { if (e.code === 'EPERM') process.exit(1); } }
  if (git(['branch', '--show-current']) !== 'autopilot/build') { console.error('switch to autopilot/build first'); process.exit(1); }
  if (git(['remote', '-v']).includes('github.com')) { console.error('this clone must not have a GitHub remote: its origin is the local repo'); process.exit(1); }
  if (!treeClean()) { console.error('commit or stash your changes first'); process.exit(1); }
  writeFileSync(LOCK, String(process.pid)); process.on('exit', () => rmSync(LOCK, { force: true }));
  rmSync(STOP, { force: true });
  const seal = harness();
  let waits = 0; let agyWaits = 0; let doneOne = false;
  log('started');
  for (let n = 0; n < MAX_SESSIONS; n++) {
    if (existsSync(STOP)) { log('stopped: .autopilot/STOP was found'); break; }
    const task = nextTask();
    if (!task || (ONCE && doneOne)) break;
    const st = get(task.id);
    let role = st.status === 'review' ? 'verifier' : 'builder';
    if (role === 'verifier') {
      if (!verifiedHead()) {
        const g = gate();
        if (!g.ok) { const b = bounce(task.id, `autopilot/verify.sh fails on the submitted tree:\n${g.tail ?? 'the tree changed after verify.sh passed'}`); log(`${task.id} gate failed before checking -> ${b.status}`); n--; continue; }
      }
      const wantsPrecheck = agyInstalled() && AGY_PRECHECK && task.precheck !== false && st.prechecked !== headTree() && st.precheckTried !== headTree();
      if (wantsPrecheck && !agyUp() && AGY_FALLBACK === 'wait' && agyWaits < MAX_AGY_WAITS) {
        agyWaits++;
        log(`agy is resting until ${new Date(agyOffUntil).toLocaleTimeString('en-IN')}; waiting for its pre-check of ${task.id} instead of checking on Claude`);
        n--; await sleep(agyOffUntil - Date.now() + 5_000); continue;
      }
      if (wantsPrecheck && agyUp()) role = 'precheck';
    }
    if (role === 'builder' && agyBuilds(task) && !agyUp() && AGY_FALLBACK === 'wait' && agyWaits < MAX_AGY_WAITS) {
      agyWaits++;
      log(`agy is resting until ${new Date(agyOffUntil).toLocaleTimeString('en-IN')}; waiting for it instead of building ${task.id} on Claude`);
      n--; await sleep(agyOffUntil - Date.now() + 5_000); continue;
    }
    if (role === 'builder') set(task.id, { status: 'doing' });
    if (role === 'precheck') set(task.id, { precheckTried: headTree() });
    const engine = role === 'precheck' || (role === 'builder' && agyBuilds(task) && agyUp()) ? 'agy' : 'claude';
    log(`${task.id} ${role}${engine === 'agy' ? ' (agy)' : role === 'builder' && task.model && get(task.id).attempts === 0 ? ` (${task.model})` : ''}: ${task.title}`);
    let r = await session(task, role, engine);
    const unfinished = () => (role === 'builder' ? get(task.id).status === 'doing' : get(task.id).status === 'review' && get(task.id).prechecked !== headTree());
    // agy can end its turn early, for example after a refused tool call. Pick the same conversation up again.
    for (let i = 0; i < 3 && engine === 'agy' && r.conversation && !r.failed && !r.timedOut && unfinished() && harness() === seal && !existsSync(STOP); i++) {
      log(`${task.id} agy stopped early, resuming`);
      r = await session(task, role, engine, r.conversation);
    }
    if (harness() !== seal) { log('stopped: harness or author-owned files changed during a session. Check git diff.'); notify('Stopped: protected files changed'); process.exitCode = 1; return; }
    tidy(task.id);
    if (engine === 'agy' && r.failed && r.text.startsWith('the agy guard did not answer')) {
      // With no Claude fallback, a broken guard would mean waiting forever: stop and say so.
      log('stopped: the agy guard did not answer correctly, so agy cannot run. Check .agents/hooks.json and .claude/hooks/agy-guard.mjs.');
      notify('Stopped: the agy guard is not working'); process.exitCode = 1; return;
    }
    if (engine === 'agy' && r.failed && unfinished()) {
      // Not the task's fault, so it costs no attempt. The next turn waits for agy, for a build or a pre-check alike.
      const rest = agyRestMs(r.text);
      agyOffUntil = Date.now() + rest;
      if (role === 'precheck') set(task.id, { precheckTried: null });
      log(`agy could not finish (${role}); agy rests for ${Math.round(rest / 60_000)} minutes: ${r.text.slice(0, 200).replace(/\n/g, ' ')}`); n--; continue;
    }
    if (role === 'precheck') {
      const s2 = get(task.id);
      log(`${task.id} agy pre-check: ${s2.status === 'review' ? (s2.prechecked === headTree() ? 'passed, Claude verifies next' : 'no verdict, Claude verifies next') : `failed -> ${s2.status}`}`);
      if (s2.status === 'blocked') { checkpoint(`autopilot: ${task.id} blocked. ${task.title}`, false); notify(`${task.id} is blocked: ${task.title}`); doneOne = true; }
      continue;
    }
    if (r.signin) { log(`stopped: Claude needs signing in again. ${r.text.slice(0, 200)}`); notify('Stopped: Claude needs signing in'); process.exitCode = 1; return; }
    if (r.outside) {
      if (++waits > 60) { log('stopped: usage limit or network problem lasted too long'); break; }
      log(`waiting 15 minutes (limit or network): ${r.text.slice(0, 160).replace(/\n/g, ' ')}`); n--; await sleep(15 * 60_000); continue;
    }
    waits = 0;
    let { status } = get(task.id);
    // agy saying "blocked" costs an attempt and goes back to agy with its own reason, so a block that was only a refused
    // tool call gets another try. With CLAUDE_REBUILD=1, Claude gets the next attempt instead, as before.
    if (engine === 'agy' && status === 'blocked') {
      status = CLAUDE_REBUILD
        ? set(task.id, { status: 'todo', attempts: AGY_BUILD_ATTEMPTS, notes: `agy (Gemini) said it was blocked; check whether you are too: ${get(task.id).notes}` }).status
        : bounce(task.id, `You said this task was blocked: ${get(task.id).notes}\nIf a tool was refused, find another way within autopilot/PROTOCOL.md. Block again only if a person really is needed.`).status;
    }
    if ((role === 'builder' && status === 'doing') || (role === 'verifier' && status === 'review')) {
      status = bounce(task.id, `${get(task.id).notes}\n${role} session ended ${r.timedOut ? 'at the time limit' : 'without finishing'}: ${r.text.slice(-400)}`.trim()).status;
      // A verifier that died says nothing about the work, so check it again instead of rebuilding.
      if (role === 'verifier' && status === 'todo') status = set(task.id, { status: 'review' }).status;
    }
    log(`${task.id} -> ${status}`);
    if (status === 'done') checkpoint(`autopilot: ${task.id} done. ${task.title}`, true);
    if (status === 'blocked') { checkpoint(`autopilot: ${task.id} blocked. ${task.title}`, false); notify(`${task.id} is blocked: ${task.title}`); }
    if (['done', 'blocked'].includes(status)) doneOne = true;
  }
  checkpoint('autopilot: status', false);
  const c = (st) => loadTasks().filter((t) => get(t.id).status === st).length;
  log(`finished: ${c('done')} done, ${c('blocked')} blocked, ${loadTasks().length - c('done') - c('blocked')} left. See autopilot/STATUS.md and autopilot/RELEASE-QUEUE.md`);
  notify(`${c('done')} done, ${c('blocked')} blocked`);
}
main();
