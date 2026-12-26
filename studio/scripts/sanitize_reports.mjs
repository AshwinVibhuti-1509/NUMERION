/**
 * Strips absolute local machine/user paths from JSON test reports so public-facing
 * verification evidence contains only repository-relative paths (NS-D006).
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const studioRoot = path.resolve(__dirname, "..");
const repoRoot = path.resolve(studioRoot, "..");
const resultsDir = path.join(studioRoot, "test-results");

function normalizePathText(raw) {
  const repoPosix = repoRoot.replace(/\\/g, "/");
  const repoWin = repoRoot.replace(/\//g, "\\");
  const repoWinEsc = repoWin.replace(/\\/g, "\\\\");
  const nodeEsc = JSON.stringify(process.execPath).slice(1, -1);
  return raw
    .split(nodeEsc).join("node")
    .split(repoPosix + "/").join("")
    .split(repoPosix).join(".")
    .split(repoWinEsc + "\\\\").join("")
    .split(repoWinEsc).join(".")
    .split(repoWin + "\\").join("")
    .split(repoWin).join(".");
}

for (const fname of fs.readdirSync(resultsDir)) {
  if (!fname.endsWith(".json")) continue;
  const fpath = path.join(resultsDir, fname);
  const original = fs.readFileSync(fpath, "utf-8");
  const cleaned = normalizePathText(original);
  // Confirm no C:\Users\ or C:/Users/ leakage remains
  if (/C:[\\/]+Users[\\/]+/i.test(cleaned)) {
    throw new Error(`Local user path still present in ${fname}`);
  }
  fs.writeFileSync(fpath, cleaned, "utf-8");
  console.log(`Sanitized ${fname}`);
}
