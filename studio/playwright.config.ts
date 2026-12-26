import { defineConfig, devices } from "@playwright/test";

const PORT = Number(process.env.STUDIO_E2E_PORT || 4188);
const HOST = "localhost";
const BASE = `http://${HOST}:${PORT}`;

export default defineConfig({
  testDir: "./tests/e2e",
  timeout: 240_000,
  expect: {
    timeout: 60_000,
  },
  fullyParallel: false,
  retries: 0,
  workers: 1,
  reporter: [["list"], ["json", { outputFile: "test-results/playwright-report.json" }]],
  use: {
    baseURL: BASE,
    trace: "on-first-retry",
    viewport: { width: 1440, height: 900 },
  },
  ...(process.env.STUDIO_EXTERNAL_SERVER
    ? {}
    : {
        webServer: {
          command: `node ./node_modules/vite/bin/vite.js preview --host ${HOST} --port ${PORT} --strictPort`,
          url: BASE,
          reuseExistingServer: !process.env.CI,
          timeout: 60_000,
        },
      }),
  projects: [
    {
      name: "chromium-desktop",
      use: { ...devices["Desktop Chrome"], viewport: { width: 1440, height: 900 } },
    },
  ],
});
