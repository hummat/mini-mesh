import { defineConfig } from "@playwright/test";

/** Opens exported pages from disk, as someone who was sent one would. Needs `npm run build` first. */
export default defineConfig({
  testDir: "tests/e2e",
  testMatch: "*.e2e.ts",
  globalSetup: "./tests/e2e/export.ts",
  timeout: 90_000,
  expect: { timeout: 30_000 },
  workers: 2,
  forbidOnly: true,
  use: { viewport: { width: 1280, height: 800 }, screenshot: "only-on-failure" },
  projects: [
    {
      name: "chromium",
      use: { browserName: "chromium", launchOptions: { args: ["--enable-unsafe-swiftshader"] } },
    },
    {
      name: "firefox",
      use: { browserName: "firefox", launchOptions: { firefoxUserPrefs: { "webgl.force-enabled": true } } },
    },
  ],
});
