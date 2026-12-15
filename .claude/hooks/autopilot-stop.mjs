#!/usr/bin/env node
// Stop. Only active in unattended runs. Keeps a session going until its task is
// actually handed over, and gives up after five pushes so it can never loop.
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { RUN, get, headTree, treeClean, verifiedHead } from '../../autopilot/task.mjs';

/** Why this session may not stop yet, or null. Also used by agy-guard.mjs. */
export function stopReason(sid = 'x') {
  const id = process.env.AUTOPILOT_TASK;
  const role = process.env.AUTOPILOT_ROLE;
  const verifier = role === 'verifier' || role === 'precheck';
  const f = join(RUN, `stops-${sid}`);
  let n = 0; try { n = Number(readFileSync(f, 'utf8')) || 0; } catch {}
  const { status, prechecked } = get(id);
  const waiting = status === 'review' && (role !== 'precheck' || prechecked !== headTree());
  let why = null;
  if (!treeClean()) why = 'There are uncommitted changes. Commit what belongs to the task and remove what does not.';
  else if (verifier && waiting) why = `You have not given a verdict. Run: node autopilot/task.mjs pass ${id} "notes"   or   node autopilot/task.mjs fail ${id} "what is wrong"`;
  else if (!verifier && !['review', 'blocked'].includes(status)) {
    why = verifiedHead()
      ? `The checks pass but ${id} is not handed over. Write autopilot/evidence/${id}.md, commit, run autopilot/verify.sh again, then: node autopilot/task.mjs submit ${id}`
      : `${id} is not finished. Carry on until autopilot/verify.sh passes on a committed tree, then submit it. If it truly needs a person, use: node autopilot/task.mjs block ${id} "what is needed and from whom"`;
  }
  if (!why || n >= 5) return null;
  mkdirSync(RUN, { recursive: true });
  writeFileSync(f, String(n + 1));
  return why;
}

if (process.argv[1] === fileURLToPath(import.meta.url) && process.env.AUTOPILOT === '1') {
  const why = stopReason(JSON.parse(readFileSync(0, 'utf8') || '{}').session_id);
  if (why) console.log(JSON.stringify({ decision: 'block', reason: why }));
}
