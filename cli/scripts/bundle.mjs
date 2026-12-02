// Before packing: copy the skill into the package (so the command installs the version it was released
// with, and needs no GitHub access), and write the product's address from INFERENCE_TRACKER_SITE.
import { cpSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
rmSync(join(root, "skills"), { recursive: true, force: true });
cpSync(join(root, "..", "skills", "track-ai-calls"), join(root, "skills", "track-ai-calls"), { recursive: true });
const site = process.env.INFERENCE_TRACKER_SITE;
if (!site) throw new Error("Set INFERENCE_TRACKER_SITE to the product's address before packing.");
writeFileSync(join(root, "site.json"), JSON.stringify({ site }) + "\n");
