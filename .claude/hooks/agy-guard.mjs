#!/usr/bin/env node
// The same limits as autopilot-guard.mjs and autopilot-stop.mjs, for sessions
// run by agy (Google's Antigravity CLI). Wired up in .agents/hooks.json and
// only active in unattended runs.
//
// agy lets a call through when a hook crashes, so everything here ends in an
// explicit answer, and run.mjs tests this file before every agy session.
import { readFileSync } from 'node:fs';
import { homedir } from 'node:os';
import { dirname, join, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { QUEUE, check } from './autopilot-guard.mjs';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..', '..');
const HARMLESS = ['search_web', 'update_steps', 'manage_task', 'list_resources', 'read_resource'];

export function checkAgy({ toolCall: { name = '', args = {} } = {}, cwd }, root) {
  if (name === 'run_command') {
    if (typeof args.CommandLine !== 'string') return 'The guard could not read this command.';
    return check({ tool_name: 'Bash', tool_input: { command: args.CommandLine }, cwd }, root);
  }
  if (name === 'write_file' || name === 'edit_file') {
    if (typeof args.Path !== 'string') return 'The guard could not read this path.';
    return check({ tool_name: 'Write', tool_input: { file_path: args.Path }, cwd }, root);
  }
  if (name === 'read_file') {
    if (typeof args.Path !== 'string') return 'The guard could not read this path.';
    const p = resolve(cwd ?? root, args.Path);
    const why = check({ tool_name: 'Read', tool_input: { file_path: p }, cwd }, root);
    if (why) return why;
    const ok = [root, '/tmp', '/private/tmp', ...['brain', 'mcp/playwright', 'mcp/context7'].map((d) => join(homedir(), '.gemini/antigravity-cli', d))].some((d) => p === d || p.startsWith(d + sep));
    return ok ? null : 'Read only inside this repo or /tmp.';
  }
  if (name === 'call_mcp_tool') {
    const server = args.ServerName ?? args.serverName ?? args.Server ?? args.server;
    if (!['context7', 'playwright'].includes(server)) return 'Only Context7 and Playwright are available in an unattended run.';
    const tool = args.ToolName ?? args.toolName ?? args.Tool ?? args.tool ?? '';
    let input = args.Arguments ?? args.arguments ?? args.Args ?? args.args ?? {};
    if (typeof input === 'string') { try { input = JSON.parse(input); } catch { input = {}; } }
    return check({ tool_name: `mcp__${server}__${tool}`, tool_input: input, cwd }, root);
  }
  // Anything else, including tools added by a later agy version, is refused.
  return HARMLESS.includes(name) ? null : `${name || 'This tool'} is not available in an unattended run. Do the work yourself in this session.`;
}

async function main(kind) {
  if (process.env.AUTOPILOT !== '1') return {};
  const input = JSON.parse(readFileSync(0, 'utf8'));
  if (kind === 'stop') {
    const { stopReason } = await import('./autopilot-stop.mjs');
    const why = stopReason(input.conversationId);
    return why ? { decision: 'continue', reason: why } : {};
  }
  const why = checkAgy(input, ROOT);
  return why ? { decision: 'deny', reason: `${why} ${QUEUE}` } : {};
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const kind = process.argv[2];
  let out;
  try { out = await main(kind); } catch (e) { out = kind === 'stop' ? {} : { decision: 'deny', reason: `The guard could not read this call (${e.message}), so it is refused.` }; }
  console.log(JSON.stringify(out));
}
