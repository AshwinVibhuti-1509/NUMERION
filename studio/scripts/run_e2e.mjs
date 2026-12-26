/**
 * Clean cross-platform Playwright E2E runner.
 * Starts Vite's programmatic preview server in-process so Windows process teardown
 * never hangs, allowing Playwright to exit with code 0 and flush playwright-report.json.
 */
import { spawn } from "node:child_process";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { preview } from "vite";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const studioRoot = path.resolve(__dirname, "..");
const port = Number(process.env.STUDIO_E2E_PORT || 4192);
const host = "localhost";

async function main() {
  const server = await preview({
    root: studioRoot,
    preview: {
      host,
      port,
      strictPort: true,
    },
  });

  const pwBin = path.join(studioRoot, "node_modules", "@playwright", "test", "cli.js");
  const extraArgs = process.argv.slice(2);

  const exitCode = await new Promise((resolve) => {
    const child = spawn(process.execPath, [pwBin, "test", ...extraArgs], {
      cwd: studioRoot,
      stdio: "inherit",
      env: {
        ...process.env,
        STUDIO_E2E_PORT: String(port),
        STUDIO_EXTERNAL_SERVER: "1",
      },
    });
    child.on("close", (code) => resolve(code ?? 1));
    child.on("error", () => resolve(1));
  });

  await new Promise((resolve) => server.httpServer.close(() => resolve()));
  process.exit(exitCode);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
