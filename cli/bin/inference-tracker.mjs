#!/usr/bin/env node
// npx inference-tracker [track | login | logout | report]
//
// track (the default): signs in, finds the repo (or the repos in this folder) and its project, installs the
// track-ai-calls skill into the coding agents on this computer, and starts one of them on it. The agent does
// the work in its own session, asking its questions there; this command only sets it up.
// report: sends a run's .inference-tracker/state.json to the product. The skill runs it at the end.

import { spawn, spawnSync } from "node:child_process";
import { createHash, randomBytes } from "node:crypto";
import { existsSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { homedir, hostname } from "node:os";
import { dirname, join, resolve } from "node:path";
import { createInterface } from "node:readline/promises";
import { fileURLToPath } from "node:url";

const HERE = dirname(fileURLToPath(import.meta.url));
const PKG = JSON.parse(readFileSync(join(HERE, "..", "package.json"), "utf8"));
const SKILL = "track-ai-calls";
const CONFIG = join(process.env.XDG_CONFIG_HOME || join(homedir(), ".config"), "inference-tracker");
const AUTH_FILE = join(CONFIG, "auth.json");
const CONNECTIONS_ENV = "INFERENCE_TRACKER_CONNECTIONS";

// The product's address: INFERENCE_TRACKER_SITE, else the one this package was built for.
function site() {
  const fromEnv = process.env.INFERENCE_TRACKER_SITE;
  if (fromEnv) return fromEnv.replace(/\/+$/, "");
  const file = join(HERE, "..", "site.json");
  if (existsSync(file)) return JSON.parse(readFileSync(file, "utf8")).site.replace(/\/+$/, "");
  fail("No product address: set INFERENCE_TRACKER_SITE.");
}

const say = (s = "") => process.stdout.write(s + "\n");
const dim = (s) => (process.stdout.isTTY ? `\x1b[2m${s}\x1b[0m` : s);
const bold = (s) => (process.stdout.isTTY ? `\x1b[1m${s}\x1b[0m` : s);
function fail(message) {
  process.stderr.write(message + "\n");
  process.exit(1);
}

// ---- Signing in -------------------------------------------------------------------------------------------

function savedToken() {
  try {
    const a = JSON.parse(readFileSync(AUTH_FILE, "utf8"));
    return a.site === site() ? a.token : null;
  } catch {
    return null;
  }
}

async function api(path, { method = "GET", body, token = savedToken() } = {}) {
  let res;
  try {
    res = await fetch(site() + path, {
      method,
      headers: { "content-type": "application/json", ...(token ? { authorization: `Bearer ${token}` } : {}) },
      body: body ? JSON.stringify(body) : undefined,
    });
  } catch {
    fail(`Can't reach ${site()}. Check the connection and try again.`);
  }
  const data = await res.json().catch(() => ({}));
  return { status: res.status, data };
}

function openBrowser(url) {
  const cmd = process.platform === "darwin" ? "open" : process.platform === "win32" ? "cmd" : "xdg-open";
  const args = process.platform === "win32" ? ["/c", "start", "", url] : [url];
  try {
    spawn(cmd, args, { stdio: "ignore", detached: true }).unref();
  } catch {
    // Printed below anyway.
  }
}

// The browser hands the code back to a server on this computer only (127.0.0.1, a port the system picks).
async function login() {
  const verifier = randomBytes(32).toString("base64url");
  const challenge = createHash("sha256").update(verifier).digest("base64url");
  const state = randomBytes(16).toString("base64url");

  const code = await new Promise((done, broke) => {
    const server = createServer((req, res) => {
      const u = new URL(req.url, "http://127.0.0.1");
      if (u.pathname !== "/callback") return res.writeHead(404).end();
      const ok = u.searchParams.get("state") === state && u.searchParams.get("code");
      res.writeHead(200, { "content-type": "text/html; charset=utf-8" });
      res.end(
        `<!doctype html><meta charset="utf-8"><title>${PKG.name}</title><body style="font:16px system-ui;display:grid;place-items:center;height:90vh;color:#222">` +
          (ok ? "Signed in. You can close this tab and go back to the terminal." : "Sign-in didn't finish. Go back to the terminal.") +
          "</body>",
      );
      server.close();
      ok ? done(u.searchParams.get("code")) : broke(new Error(u.searchParams.get("error") === "refused" ? "Sign-in was cancelled." : "Sign-in didn't finish."));
    });
    server.listen(0, "127.0.0.1", () => {
      const port = server.address().port;
      const url = `${site()}/cli/login?port=${port}&state=${state}&challenge=${challenge}`;
      say(`Signing in: your browser opens ${dim(site())}`);
      say(dim(`If it doesn't, open: ${url}`));
      openBrowser(url);
    });
    setTimeout(() => {
      server.close();
      broke(new Error("Sign-in timed out. Run the command again."));
    }, 5 * 60_000).unref();
  }).catch((e) => fail(e.message));

  const { status, data } = await api("/api/cli/token", { method: "POST", body: { code, verifier, name: hostname() }, token: null });
  if (status !== 200 || !data.token) fail(data.message || "Sign-in didn't finish. Run the command again.");
  mkdirSync(CONFIG, { recursive: true, mode: 0o700 });
  writeFileSync(AUTH_FILE, JSON.stringify({ site: site(), token: data.token }), { mode: 0o600 });
  say("Signed in.");
  return data.token;
}

async function signedIn() {
  const token = savedToken();
  if (token) {
    const { status } = await api("/api/cli/projects");
    if (status === 200) return token;
  }
  return login();
}

async function logout() {
  const token = savedToken();
  if (token) await api("/api/cli/signout", { method: "POST" });
  rmSync(AUTH_FILE, { force: true });
  say("Signed out.");
}

// ---- Repos and projects -----------------------------------------------------------------------------------

const git = (dir, ...args) => spawnSync("git", ["-C", dir, ...args], { encoding: "utf8" });

// "owner/name" from the repo's origin remote, as GitHub names it.
function repoOf(dir) {
  const url = git(dir, "remote", "get-url", "origin").stdout.trim();
  const m = /github\.com[:/]+([^/]+)\/([^/]+?)(?:\.git)?\/?$/.exec(url);
  return m ? `${m[1]}/${m[2]}` : null;
}

// The repo this is, or the repos in this folder (one level down).
function reposHere(dir) {
  const top = git(dir, "rev-parse", "--show-toplevel");
  if (top.status === 0) return [{ dir: top.stdout.trim(), repo: repoOf(top.stdout.trim()) }];
  const all = readdirSync(dir, { withFileTypes: true })
    .filter((e) => e.isDirectory() && existsSync(join(dir, e.name, ".git")))
    .map((e) => ({ dir: join(dir, e.name), repo: repoOf(join(dir, e.name)) }));
  // Several folders of the same repo (copies, worktrees): one, preferring the folder named like the repo.
  const byRepo = new Map();
  for (const r of all) {
    if (!r.repo) continue;
    const had = byRepo.get(r.repo.toLowerCase());
    if (!had || r.dir.endsWith("/" + r.repo.split("/")[1])) byRepo.set(r.repo.toLowerCase(), r);
  }
  return [...all.filter((r) => !r.repo), ...byRepo.values()];
}

let rl;
async function ask(question, choices) {
  rl ??= createInterface({ input: process.stdin, output: process.stdout });
  say(question);
  choices.forEach((c, i) => say(`  ${i + 1}. ${c}`));
  for (;;) {
    const a = (await rl.question(dim(`Number (1-${choices.length}): `))).trim();
    const n = Number(a || "1");
    if (Number.isInteger(n) && n >= 1 && n <= choices.length) return n - 1;
  }
}

async function lookUp(repo) {
  const { status, data } = await api(`/api/cli/projects?repo=${encodeURIComponent(repo)}`);
  if (status !== 200) fail(data.message || "Couldn't read your projects.");
  return data;
}

// The project of a repo the product doesn't know yet: the projects of the repos beside it first.
async function chooseProject(repo, all, near) {
  const label = (p) => `${p.name} ${dim(`(${p.workspace})`)}`;
  if (!all.length) fail(`You have no projects yet. Make one at ${site()}/projects, then run this again.`);
  const first = near.length ? near : all;
  const i = await ask(`Which project is ${bold(repo)} part of?`, [...first.map(label), ...(near.length ? ["Another project"] : []), "Skip this repo"]);
  if (i < first.length) return first[i];
  if (!near.length || i === first.length + 1) return null;
  const j = await ask(`Which project is ${bold(repo)} part of?`, [...all.map(label), "Skip this repo"]);
  return j < all.length ? all[j] : null;
}

// ---- Agents -----------------------------------------------------------------------------------------------

// The agents this command can start, with the skill installed: how each takes a first message.
const STARTABLE = [
  { id: "claude-code", name: "Claude Code", bin: "claude", args: (p) => [p] },
  { id: "codex", name: "Codex", bin: "codex", args: (p) => [p] },
  { id: "cursor", name: "Cursor", bin: "cursor-agent", args: (p) => [p] },
];
const onPath = (bin) => spawnSync(process.platform === "win32" ? "where" : "which", [bin], { stdio: "ignore" }).status === 0;

// Installs the skill shipped in this package for every coding agent found on this computer, for the person
// (not into the repo), with the open skills installer (skills.sh): the same place each agent looks.
async function installSkill() {
  const { detectAgents, installSkills } = await import("skills");
  const { agents } = await detectAgents({ cwd: process.cwd() });
  const ids = agents.map((a) => a.id ?? a);
  const targets = ids.length ? ids : ["universal"];
  // Packed, the skill is in the package; in a checkout of the repo, it's next to this folder.
  const packed = join(HERE, "..", "skills");
  const source = existsSync(packed) ? packed : join(HERE, "..", "..", "skills");
  const result = await installSkills(source, {
    cwd: process.cwd(),
    skills: [SKILL],
    agents: targets,
    scope: "global",
    telemetry: false,
  });
  for (const f of result.failed ?? []) say(dim(`Couldn't install for ${f.agent ?? "an agent"}: ${f.message}`));
  return ids;
}

// ---- track ------------------------------------------------------------------------------------------------

async function track(args = []) {
  say(bold(`${PKG.name} ${PKG.version}`));
  await signedIn();

  const here = process.cwd();
  const found = reposHere(here);
  if (!found.length) fail("No git repo here. Run this in a repo, or in a folder that holds your repos.");
  const unnamed = found.filter((r) => !r.repo);
  for (const r of unnamed) say(dim(`Skipped ${r.dir}: no GitHub remote.`));
  const repos = found.filter((r) => r.repo);
  if (!repos.length) fail("These repos have no GitHub remote, so their records couldn't name them.");

  // Each repo's project, and the connection string its code sends records with.
  const connections = {};
  const keys = new Map();
  const looked = await Promise.all(repos.map((r) => lookUp(r.repo)));
  const all = looked[0].projects;
  const byId = new Map(all.map((p) => [p.id, p]));
  const near = [...new Set(looked.flatMap((l) => l.match))].map((id) => byId.get(id)).filter(Boolean);
  for (const [i, r] of repos.entries()) {
    const match = looked[i].match.map((id) => byId.get(id)).filter(Boolean);
    const p = match.length === 1 ? match[0] : await chooseProject(r.repo, all, match.length ? match : near);
    if (!p) continue;
    if (!keys.has(p.id)) {
      const { status, data } = await api("/api/cli/connection", { method: "POST", body: { project: p.id } });
      keys.set(p.id, status === 200 ? data.dsn : null);
      if (status !== 200) say(dim(data.message || "Couldn't get the project's key: the agent will ask for it."));
    }
    connections[r.repo] = { project: p.id, name: p.name, dsn: keys.get(p.id) };
    say(`${bold(r.repo)} → ${p.name}`);
  }
  if (!Object.keys(connections).length) fail("Nothing to do.");

  say("Installing the skill for your coding agents…");
  const installed = await installSkill();
  const startable = args.includes("--print") ? [] : STARTABLE.filter((a) => (installed.includes(a.id) || !installed.length) && onPath(a.bin));

  const many = Object.keys(connections).length > 1;
  const prompt = many
    ? `Use the ${SKILL} skill to bring AI-call tracking up to date in the repos in this folder: ${Object.keys(connections).join(", ")}.`
    : `Use the ${SKILL} skill to bring this repo's AI-call tracking up to date.`;
  const env = { ...process.env, [CONNECTIONS_ENV]: JSON.stringify(connections) };

  if (!startable.length) {
    say();
    say("Open your coding agent in this folder and say:");
    say(`  ${prompt}`);
    say(dim(`It needs ${CONNECTIONS_ENV} in its environment for the keys; without it, it asks for them.`));
    return;
  }
  const agent = startable.length === 1 ? startable[0] : startable[await ask("Which agent should do it?", startable.map((a) => a.name))];
  rl?.close();
  say(`Starting ${agent.name}…`);
  const child = spawn(agent.bin, agent.args(prompt), { stdio: "inherit", env, cwd: here });
  child.on("exit", (code) => process.exit(code ?? 0));
}

// ---- report -----------------------------------------------------------------------------------------------

async function report(args) {
  const file = resolve(args.find((a) => !a.startsWith("--")) ?? join(".inference-tracker", "state.json"));
  let state;
  try {
    state = JSON.parse(readFileSync(file, "utf8"));
  } catch (e) {
    fail(`Can't read ${file}: ${e.message}`);
  }
  const flag = args.find((a) => a.startsWith("--project="));
  let project = flag?.slice("--project=".length);
  if (!project) {
    const known = JSON.parse(process.env[CONNECTIONS_ENV] || "{}");
    const hit = Object.entries(known).find(([repo]) => repo.toLowerCase() === String(state.repo).toLowerCase());
    project = hit?.[1].project;
  }
  if (!savedToken()) await login();
  if (!project) {
    const { data } = await api(`/api/cli/projects?repo=${encodeURIComponent(state.repo)}`);
    if (data.match?.length === 1) project = data.match[0];
    else fail("Which project is this repo part of? Run it again with --project=<id> (the id is in the project's address).");
  }
  const { status, data } = await api("/api/cli/report", { method: "POST", body: { project, report: state } });
  if (status === 422) fail(`state.json doesn't fit its shape:\n${data.errors.map((e) => `  - ${e}`).join("\n")}`);
  if (status !== 200) fail(data.message || `Couldn't send it (${status}).`);
  say(`Sent: ${state.repo} is ${String(state.state).replace(/_/g, " ")}.`);
}

// ---- main -------------------------------------------------------------------------------------------------

const argv = process.argv.slice(2);
const [cmd, ...rest] = argv[0] && !argv[0].startsWith("--print") ? argv : ["track", ...argv];
const major = Number(process.versions.node.split(".")[0]);
if (major < 22) fail(`${PKG.name} needs Node.js 22.20 or later (this is ${process.versions.node}).`);

const COMMANDS = { track: () => track(rest), login: async () => void (await login()), logout, report: () => report(rest) };
if (cmd === "--version" || cmd === "-v") say(PKG.version);
else if (cmd === "--help" || cmd === "-h" || !COMMANDS[cmd]) {
  say(`${PKG.name} ${PKG.version}

  npx ${PKG.name}           set up tracking in this repo, with your coding agent
  npx ${PKG.name} --print   the same, but print what to tell your agent instead of starting it
  npx ${PKG.name} report    send .inference-tracker/state.json (the skill runs this)
  npx ${PKG.name} login     sign in
  npx ${PKG.name} logout    sign out`);
  if (cmd !== "--help" && cmd !== "-h") process.exit(1);
} else await COMMANDS[cmd]();
