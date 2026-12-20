#!/usr/bin/env node
// The one way task state changes. Definitions are in tasks.json (tracked);
// state is in .autopilot/state.json (untracked, this machine only).
//
//   task.mjs list | next | show T05
//   task.mjs submit T05            builder: ready for checking
//   task.mjs block T05 "reason"    builder: cannot go on without a person
//   task.mjs pass T05 "notes"      verifier (done) or agy pre-check (on to the Claude verifier)
//   task.mjs fail T05 "notes"      verifier or agy pre-check
//   task.mjs retry T05             you: put a blocked task back in the queue
import { readFileSync, writeFileSync, mkdirSync, existsSync, renameSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

export const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..');
export const RUN = join(ROOT, '.autopilot');
const STATE = join(RUN, 'state.json');
export const MAX_ATTEMPTS = 3;

export const loadTasks = () => JSON.parse(readFileSync(join(ROOT, 'autopilot/tasks.json'), 'utf8')).tasks;
export const loadState = () => (existsSync(STATE) ? JSON.parse(readFileSync(STATE, 'utf8')) : {});
export function saveState(s) {
  mkdirSync(RUN, { recursive: true });
  writeFileSync(STATE + '.tmp', JSON.stringify(s, null, 2));
  renameSync(STATE + '.tmp', STATE);
}
const blank = { status: 'todo', attempts: 0, notes: '' };
export const get = (id) => ({ ...blank, ...loadState()[id] });
export function set(id, patch) {
  const s = loadState();
  s[id] = { ...blank, ...s[id], ...patch, at: new Date().toISOString() };
  saveState(s);
  return s[id];
}
// A failed check or a crashed session costs an attempt; after three the task
// is parked so one bad task cannot eat the whole run.
export function bounce(id, notes) {
  const attempts = get(id).attempts + 1;
  return set(id, { attempts, notes, status: attempts >= MAX_ATTEMPTS ? 'blocked' : 'todo' });
}
export function nextTask() {
  const s = loadState();
  const st = (id) => s[id]?.status ?? 'todo';
  const tasks = loadTasks();
  return tasks.find((t) => st(t.id) === 'review')
    ?? tasks.find((t) => ['todo', 'doing'].includes(st(t.id)) && t.deps.every((d) => st(d) === 'done'))
    ?? null;
}
const git = (...a) => execFileSync('git', a, { cwd: ROOT, encoding: 'utf8' }).trim();
export const treeClean = () => git('status', '--porcelain') === '';
export const headTree = () => git('rev-parse', 'HEAD^{tree}');
export const verifiedHead = () => {
  const f = join(RUN, 'verified-tree');
  return existsSync(f) && readFileSync(f, 'utf8').trim() === headTree();
};

function main([cmd, id, ...rest]) {
  const text = rest.join(' ').trim();
  const die = (m) => { console.error(m); process.exit(1); };
  const role = process.env.AUTOPILOT_ROLE;
  if (['show', 'submit', 'block', 'pass', 'fail', 'retry'].includes(cmd) && !loadTasks().some((t) => t.id === id)) die(`no task ${id}`);
  if (process.env.AUTOPILOT === '1' && id && cmd !== 'show' && id !== process.env.AUTOPILOT_TASK) die(`this session is only for ${process.env.AUTOPILOT_TASK}`);
  switch (cmd) {
    case 'list':
      for (const t of loadTasks()) { const s = get(t.id); console.log(`${t.id}  ${s.status.padEnd(8)} ${t.title}${s.notes && s.status !== 'done' ? `  — ${s.notes.slice(0, 120)}` : ''}`); }
      return;
    case 'next': console.log(nextTask()?.id ?? 'none'); return;
    case 'show': console.log(JSON.stringify({ ...loadTasks().find((t) => t.id === id), state: get(id) }, null, 2)); return;
    case 'submit':
      if (role === 'verifier' || role === 'precheck') die('the verifier does not submit');
      if (!treeClean()) die('commit your work first: the tree is not clean');
      if (!verifiedHead()) die('run autopilot/verify.sh on the committed tree first');
      if (!existsSync(join(ROOT, `autopilot/evidence/${id}.md`))) die(`write autopilot/evidence/${id}.md first`);
      set(id, { status: 'review', submitted: git('rev-parse', 'HEAD') }); break;
    case 'block':
      if (role === 'verifier' || role === 'precheck') die('the verifier gives a verdict: pass or fail');
      if (text.length < 20) die('say what is needed, from whom, and what you tried');
      set(id, { status: 'blocked', notes: text }); break;
    case 'pass':
      if (process.env.AUTOPILOT === '1' && role !== 'verifier' && role !== 'precheck') die('only the verifier can pass a task');
      if (!treeClean()) die('the tree is not clean');
      if (!verifiedHead()) die('run autopilot/verify.sh first');
      if (get(id).status !== 'review') die(`${id} is not waiting for a check`);
      // An agy pre-check pass only lets the task through to the Claude verifier, for this exact tree.
      if (role === 'precheck') { set(id, { prechecked: headTree(), precheckNotes: text }); console.log(`${id}: pre-check passed, a Claude verifier checks it next`); return; }
      // The verifier may fix Markdown text before passing (DECISIONS #44), nothing else.
      if (role === 'verifier' && get(id).submitted) {
        const changed = git('diff', '--name-only', `${get(id).submitted}..HEAD`).split('\n').filter(Boolean);
        const other = changed.filter((f) => !f.endsWith('.md'));
        if (other.length) die(`as the verifier you may change Markdown only; your commits also change: ${other.join(', ')}. Revert those with a new commit, or fail the task.`);
      }
      set(id, { status: 'done', notes: text }); break;
    case 'fail':
      if (process.env.AUTOPILOT === '1' && role !== 'verifier' && role !== 'precheck') die('only the verifier can fail a task');
      if (get(id).status !== 'review') die(`${id} is not waiting for a check`);
      if (text.length < 20) die('say exactly what is wrong');
      bounce(id, role === 'precheck' ? `agy pre-check: ${text}` : text); break;
    case 'retry':
      if (process.env.AUTOPILOT === '1') die('only a person can retry a blocked task');
      set(id, { status: 'todo', attempts: 0 }); break;
    default: die('usage: task.mjs list|next|show|submit|block|pass|fail|retry [id] [text]');
  }
  console.log(`${id}: ${get(id).status}`);
}
if (process.argv[1] === fileURLToPath(import.meta.url)) main(process.argv.slice(2));
