import { defineConfig } from "@playwright/test";

/** Picture quality, measured on a graphics card: `npm run quality`, after `npm run build`. Not part of CI. */
export default defineConfig({
  testDir: "tests/quality",
  testMatch: "*.quality.ts",
  timeout: 180_000,
  workers: 1,
  reporter: "list",
  use: {
    viewport: { width: 1280, height: 800 },
    channel: "chromium",
    launchOptions: {
      args: [
        "--enable-unsafe-webgpu",
        "--ignore-gpu-blocklist",
        "--use-angle=vulkan",
        "--disable-vulkan-surface",
        "--enable-features=Vulkan",
      ],
    },
  },
});
