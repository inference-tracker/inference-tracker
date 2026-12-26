// The package carries the skill as it is in the repo: packed for real, then compared file by file.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, readdirSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

const cli = join(dirname(fileURLToPath(import.meta.url)), "..");
const files = (dir) =>
  Object.fromEntries(
    readdirSync(dir, { recursive: true, withFileTypes: true })
      .filter((e) => e.isFile() && e.name !== ".DS_Store")
      .map((e) => join(e.parentPath, e.name))
      .sort()
      .map((path) => [path.slice(dir.length + 1), readFileSync(path, "utf8")]),
  );

test("the packed skill is the repo's", () => {
  const out = mkdtempSync(join(tmpdir(), "command-"));
  try {
    const env = { ...process.env, INFERENCE_TRACKER_SITE: "https://app.acme.test" };
    const [{ filename }] = JSON.parse(execFileSync("npm", ["pack", "--json", "--silent", "--pack-destination", out], { cwd: cli, env, encoding: "utf8" }));
    execFileSync("tar", ["-xzf", join(out, filename), "-C", out]);
    assert.deepEqual(files(join(out, "package", "skills", "track-ai-calls")), files(join(cli, "..", "skills", "track-ai-calls")));
    assert.deepEqual(readdirSync(join(out, "package", "skills")), ["track-ai-calls"]);
    assert.deepEqual(JSON.parse(readFileSync(join(out, "package", "site.json"), "utf8")), { site: "https://app.acme.test" });
    assert.ok(readFileSync(join(out, "package", "bin", "inference-tracker.mjs"), "utf8").startsWith("#!/usr/bin/env node"));
  } finally {
    rmSync(out, { recursive: true, force: true });
  }
});

test("the skill says run id, and asks for the versions the docs do", () => {
  const skill = files(join(cli, "..", "skills", "track-ai-calls"));
  const text = Object.values(skill).join("\n");
  assert.doesNotMatch(text, /the user and task|task_id=|taskId[,: }]/);
  assert.match(skill["SKILL.md"], /"inference-tracker-node": "\^0\.3\.0"/);
  for (const [, version] of text.matchAll(/"inference-tracker-node": "\^([\d.]+)"/g)) assert.equal(version, "0.3.0");
});
