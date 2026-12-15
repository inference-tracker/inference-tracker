#!/usr/bin/env node
// npx inference-tracker [track | login | logout | report]
//
// track (the default): signs in, finds the repo (or the repos in this folder) and its project, installs the
// track-ai-calls skill into the coding agents on this computer, and starts one of them on it. The agent does
// the work in its own session, asking its questions there; this command only sets it up.
// connection and report: what the skill runs, in whichever agent and app it was started from: the repo's
// connection string, and at the end its state. Both sign in through the browser when needed.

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
async function login({ quiet = false } = {}) {
  const say = quiet ? (m = "") => process.stderr.write(m + "\n") : (m = "") => process.stdout.write(m + "\n");
  const verifier = randomBytes(32).toString("base64url");
  const challenge = createHash("sha256").update(verifier).digest("base64url");
  const state = randomBytes(16).toString("base64url");

  const code = await new Promise((done, broke) => {
    // The browser may ask more than once (a retry, a reload): the answer stays the same for a few seconds
    // after the code arrives, then the server closes.
    let got = null;
    const page = (ok) => `<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>${ok ? "Signed in" : "Sign-in didn't finish"} · ${PKG.name}</title>
<style>
:root{--bg:#f8f7f4;--card:#fff;--ink:#1b1a18;--muted:#6e6a63;--line:#e7e4de;--ok:#1f8f5a;--no:#b4432f}
@media (prefers-color-scheme:dark){:root{--bg:#121513;--card:#191d1b;--ink:#e4e9e6;--muted:#98a29c;--line:#2a302d;--ok:#4cc58a;--no:#e2735f}}
*{box-sizing:border-box}html,body{height:100%;margin:0}
body{background:var(--bg);color:var(--ink);font:15px/1.5 Inter,ui-sans-serif,-apple-system,"Segoe UI",system-ui,sans-serif;display:grid;place-items:center;padding:24px;-webkit-font-smoothing:antialiased}
.card{width:100%;max-width:400px;background:var(--card);border:1px solid var(--line);border-radius:18px;padding:36px 32px 28px;text-align:center;box-shadow:0 1px 2px rgba(20,18,14,.04),0 12px 32px -12px rgba(20,18,14,.12);animation:in .35s ease-out both}
.badge{width:44px;height:44px;border-radius:50%;margin:0 auto 18px;display:grid;place-items:center;background:color-mix(in srgb,var(--s) 12%,transparent);color:var(--s)}
h1{font-size:22px;line-height:1.2;font-weight:600;letter-spacing:-.02em;margin:0 0 6px}
p{margin:0;color:var(--muted);text-wrap:balance}
.foot{margin-top:28px;padding-top:16px;border-top:1px solid var(--line);display:flex;align-items:center;justify-content:center;gap:8px;font-size:13px;font-weight:600;color:var(--ink)}
@keyframes in{from{opacity:0;transform:translateY(6px)}}
@media (prefers-reduced-motion:reduce){.card{animation:none}}
</style>
<div class="card" style="--s:var(${ok ? "--ok" : "--no"})">
<div class="badge"><svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${ok ? '<path d="M5 12.5l4.5 4.5L19 7.5"/>' : '<path d="M7 7l10 10M17 7L7 17"/>'}</svg></div>
<h1>${ok ? "Signed in" : "Sign-in didn't finish"}</h1>
<p>${ok ? "You can close this tab and go back to the terminal." : "Go back to the terminal and run the command again."}</p>
<div class="foot"><svg width="18" height="18" viewBox="0 0 64 64" aria-hidden="true"><path d="M12 59A20 20 0 0 1 52 59Z" fill="currentColor"/><path d="M8.93 23.5A26 26 0 0 0 55.07 23.5Z" fill="currentColor" transform="rotate(-13 32 37.5)"/></svg>${PKG.name}</div>
</div></html>`;
    const server = createServer((req, res) => {
      const u = new URL(req.url, "http://127.0.0.1");
      if (u.pathname !== "/callback") return res.writeHead(404, { connection: "close" }).end();
      const ok = u.searchParams.get("state") === state && !!u.searchParams.get("code");
      res.writeHead(200, { "content-type": "text/html; charset=utf-8", connection: "close" });
      res.end(page(ok || !!got));
      if (got) return;
      if (!ok) {
        server.close();
        return broke(new Error(u.searchParams.get("error") === "refused" ? "Sign-in was cancelled." : "Sign-in didn't finish."));
      }
      got = u.searchParams.get("code");
      setTimeout(() => server.close(), 3000);
      done(got);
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

async function signedIn({ quiet = false } = {}) {
  const token = savedToken();
  if (token) {
    const { status } = await api("/api/cli/projects");
    if (status === 200) return token;
  }
  return login({ quiet });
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
    const a = (await rl.question(dim(`Number (1-${choices.length}): `)).catch(() => fail("Cancelled."))).trim();
    const n = Number(a || "1");
    if (Number.isInteger(n) && n >= 1 && n <= choices.length) return n - 1;
  }
}

async function lookUp(repo) {
  const { status, data } = await api(`/api/cli/projects?repo=${encodeURIComponent(repo)}`);
  if (status !== 200) fail(data.message || "Couldn't read your projects.");
  return data;
}

// The project a repo belongs to: --project, else the one the product knows it by (connected on GitHub, or
// reported before). When that isn't clear, the projects are listed and the command stops, so whoever runs
// it (usually the agent) asks the person and runs it again with --project=<id>.
async function projectOf(repo, args) {
  const data = await lookUp(repo);
  const flag = args.find((a) => a.startsWith("--project="))?.slice("--project=".length);
  const pick = flag ?? (data.match.length === 1 ? data.match[0] : null);
  const project = data.projects.find((p) => p.id === pick);
  if (project) return project;
  const pool = data.match.length > 1 ? data.projects.filter((p) => data.match.includes(p.id)) : data.projects;
  if (!pool.length) fail(`No projects yet. Make one at ${site()}/projects, then run this again.`);
  process.stderr.write(
    `${flag ? `No project ${flag}. ` : ""}Which project is ${repo} part of? Ask the person, then run this again with --project=<id>:\n` +
      pool.map((p) => `  --project=${p.id}   ${p.name} (${p.workspace})`).join("\n") +
      "\n",
  );
  process.exit(2);
}

function repoArg(args) {
  const named = args.find((a) => !a.startsWith("--"));
  const repo = named ?? repoOf(process.cwd());
  if (!repo) fail("Which repo? Run this inside the repo, or name it: owner/name.");
  return repo;
}

// connection: the string the repo's start-up line sends records with. Only the string goes to stdout.
async function connection(args) {
  await signedIn({ quiet: true });
  const repo = repoArg(args);
  const project = await projectOf(repo, args);
  const { status, data } = await api("/api/cli/connection", { method: "POST", body: { project: project.id } });
  if (status !== 200) fail(data.message || `Couldn't get the key (${status}).`);
  process.stderr.write(`${repo} → ${project.name} (--project=${project.id})\n`);
  say(data.dsn);
}

// push: the one way the skill pushes. A public repo (or one whose visibility can't be read) must not carry
// our key in its code: anyone could send records with it. So the branch's files at HEAD are searched for a
// connection string to this product (scheme://<key>@<host>), and the push is refused if one is found.
function keyInCode(dir) {
  const host = new URL(site()).host.replace(/[.]/g, "\\.");
  const found = git(dir, "grep", "-I", "-l", "-E", `://[^/@[:space:]"'\`]+@${host}`, "HEAD");
  return found.status === 0 ? found.stdout.trim().split("\n").map((l) => l.replace(/^HEAD:/, "")) : [];
}
function visibility(repo) {
  const r = spawnSync("gh", ["repo", "view", repo, "--json", "visibility", "-q", ".visibility"], { encoding: "utf8" });
  return r.status === 0 ? r.stdout.trim().toUpperCase() : null;
}
async function push(args) {
  const top = git(process.cwd(), "rev-parse", "--show-toplevel");
  if (top.status !== 0) fail("Run this inside the repo's worktree.");
  const dir = top.stdout.trim();
  const repo = args.find((a) => !a.startsWith("--")) ?? repoOf(dir);
  const seen = repo ? visibility(repo) : null;
  if (seen !== "PRIVATE" && seen !== "INTERNAL") {
    const files = keyInCode(dir);
    if (files.length)
      fail(
        `Not pushed: ${repo ?? "this repo"} is ${seen ? "public" : "of unknown visibility, so treated as public"}, ` +
          `and the key is in its code:\n${files.map((f) => `  ${f}`).join("\n")}\n` +
          "Take the string out of the start-up line (it reads INFERENCE_TRACKER_DSN), commit, and run this again.",
      );
  }
  const r = spawnSync("git", ["-C", dir, "push", "-u", "origin", "HEAD"], { stdio: "inherit" });
  process.exit(r.status ?? 1);
}

// ---- Agents -----------------------------------------------------------------------------------------------

// Terminal agents this command can start with a first message, from each one's own docs (2026-12-03).
// Any other agent or app (a desktop app, an IDE) gets the skill all the same, and the message to paste.
const STARTABLE = [
  { id: "claude-code", name: "Claude Code", bin: "claude", args: (p) => [p] },
  { id: "codex", name: "Codex", bin: "codex", args: (p) => [p] },
  { id: "opencode", name: "OpenCode", bin: "opencode", args: (p) => ["--prompt", p] },
  { id: "gemini-cli", name: "Gemini CLI", bin: "gemini", args: (p) => ["-i", p] },
  { id: "cursor", name: "Cursor", bin: "cursor-agent", args: (p) => [p] },
];
// Desktop apps that run a coding agent (macOS). They can't be started with a message, so picking one copies
// the message, opens the app, and says what to paste where. The skill is installed for them all the same.
const APPS = [
  { app: "Claude", name: "Claude desktop app" },
  { app: "Codex", name: "Codex app" },
  { app: "ChatGPT", name: "ChatGPT desktop app (Codex)" },
  { app: "Cursor", name: "Cursor" },
  { app: "Windsurf", name: "Windsurf" },
  { app: "Visual Studio Code", name: "VS Code" },
  { app: "Zed", name: "Zed" },
];
const appsHere = () =>
  process.platform !== "darwin"
    ? []
    : APPS.filter((a) => [join("/Applications", `${a.app}.app`), join(homedir(), "Applications", `${a.app}.app`)].some((p) => existsSync(p)));

const onPath = (bin) => spawnSync(process.platform === "win32" ? "where" : "which", [bin], { stdio: "ignore" }).status === 0;

// Installs the skill shipped in this package for every coding agent found on this computer, for the person
// (not into the repo), with the open skills installer (skills.sh): the same place each agent looks.
async function installSkill() {
  const { detectAgents, installSkills } = await import("skills");
  const { agents } = await detectAgents({ cwd: process.cwd() });
  const ids = agents.map((a) => a.id ?? a);
  // Always the shared folder too (.agents/skills), which agents and apps not detected here still read.
  const targets = [...new Set([...ids, "universal"])];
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
  say(dim("Your coding agent does the work, on this computer. We never see your code: only each repo's state (counts and call names) is sent."));
  await signedIn();

  const found = reposHere(process.cwd());
  if (!found.length) fail("No git repo here. Run this in a repo, or in a folder that holds your repos.");
  const repos = found.filter((r) => r.repo).map((r) => r.repo);
  if (!repos.length) fail("These repos have no GitHub remote, so their records couldn't name them.");

  say("Installing the skill for your coding agents…");
  await installSkill();
  const startable = STARTABLE.filter((a) => onPath(a.bin));
  const prompt =
    repos.length > 1
      ? `Use the ${SKILL} skill to bring AI-call tracking up to date in the repos in this folder: ${repos.join(", ")}.`
      : `Use the ${SKILL} skill to bring this repo's AI-call tracking up to date.`;
  const printIt = () => {
    rl?.close();
    say();
    say("Open your coding agent in this folder and say:");
    say(`  ${prompt}`);
  };

  // Always the person's choice, whatever is installed: a terminal agent found here (started with the
  // message), a desktop app (the message copied), or any other agent (the message printed).
  const apps = appsHere();
  if (args.includes("--print") || !process.stdin.isTTY || (!startable.length && !apps.length)) return printIt();
  const choices = [...startable.map((a) => a.name), ...apps.map((a) => a.name), "Another agent or app (show me what to say)"];
  const i = await ask("Which agent should do it?", choices);
  if (i >= startable.length + apps.length) return printIt();
  if (i >= startable.length) {
    const app = apps[i - startable.length];
    rl?.close();
    const copied = spawnSync("pbcopy", { input: prompt }).status === 0;
    spawnSync("open", ["-a", app.app]);
    say();
    say(`${copied ? "The message is copied. " : ""}In ${app.name}, open this folder and ${copied ? "paste it" : "say"}:`);
    say(`  ${process.cwd()}`);
    if (!copied) say(`  ${prompt}`);
    return;
  }
  const agent = startable[i];
  rl?.close();
  say(`Starting ${agent.name}…`);
  const child = spawn(agent.bin, agent.args(prompt), { stdio: "inherit", cwd: process.cwd() });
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
  await signedIn({ quiet: true });
  const project = (await projectOf(String(state.repo), args)).id;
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

const COMMANDS = { track: () => track(rest), connection: () => connection(rest), report: () => report(rest), push: () => push(rest), login: async () => void (await login()), logout };
if (cmd === "--version" || cmd === "-v") say(PKG.version);
else if (cmd === "--help" || cmd === "-h" || !COMMANDS[cmd]) {
  say(`${PKG.name} ${PKG.version}

  npx ${PKG.name}           set up tracking in this repo, with your coding agent
  npx ${PKG.name} --print   the same, but print what to tell your agent instead of starting it
  npx ${PKG.name} connection [owner/name] [--project=<id>]
                              the repo's connection string (the skill runs this)
  npx ${PKG.name} report [--project=<id>]
                              send .inference-tracker/state.json (the skill runs this)
  npx ${PKG.name} push [owner/name]
                              push this branch; refused if the repo is public and has the key in its code
  npx ${PKG.name} login     sign in
  npx ${PKG.name} logout    sign out`);
  if (cmd !== "--help" && cmd !== "-h") process.exit(1);
} else await COMMANDS[cmd]();
