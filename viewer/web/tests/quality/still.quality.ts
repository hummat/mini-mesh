import { type ChildProcess, spawn } from "node:child_process";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { expect, type Page, test } from "@playwright/test";

const REPO = resolve(import.meta.dirname, "../../../..");
const RUN = "20261221T120000Z-0f1c7e5a";
const SIZE = "1920x1080";
/** Root mean square difference from the reference over the object, of 1; measured 0.004 and 0.002. */
const THRESHOLD = 0.01;

let server: ChildProcess;
let address: string;

test.beforeAll(async () => {
  const root = "viewer/fixture/data";
  server = spawn("uv", ["run", "mini-mesh-viewer", "--root", root, "--port", "8018"], { cwd: REPO });
  address = await new Promise((found, failed) => {
    server.stdout!.on("data", (text) => {
      const url = /open (\S+)/.exec(String(text))?.[1];
      if (url) found(url);
    });
    server.once("exit", (code) => failed(new Error(`the viewer ended with ${code}`)));
  });
});
test.afterAll(() => server.kill("SIGINT"));

async function still(page: Page, samples: string, denoise: boolean): Promise<string> {
  const panel = page.locator(".still");
  await panel.getByLabel("Size").selectOption(SIZE);
  await panel.getByLabel("Samples").selectOption(samples);
  await panel.getByLabel("Remove remaining noise").setChecked(denoise);
  await panel.getByRole("button", { name: "Render" }).click();
  const save = panel.getByRole("button", { name: "Save PNG" });
  await expect(save).toBeVisible({ timeout: 120_000 });
  const [file] = await Promise.all([page.waitForEvent("download"), save.click()]);
  const picture = readFileSync(await file.path()).toString("base64");
  await panel.getByRole("button", { name: "Back to the mesh" }).click();
  return picture;
}

/** Root mean square difference where REFERENCE shows the object instead of the background. */
const difference = (page: Page, picture: string, reference: string) =>
  page.evaluate(
    async (files) => {
      const [a, b] = await Promise.all(
        files.map(async (file) => {
          const bytes = Uint8Array.from(atob(file), (c) => c.charCodeAt(0));
          const image = await createImageBitmap(new Blob([bytes], { type: "image/png" }));
          const context = new OffscreenCanvas(image.width, image.height).getContext("2d")!;
          context.drawImage(image, 0, 0);
          return context.getImageData(0, 0, image.width, image.height).data;
        }),
      );
      let sum = 0;
      let count = 0;
      for (let i = 0; i < b.length; i += 4) {
        if ([0, 1, 2].every((c) => Math.abs(b[i + c] - b[c]) < 6)) continue;
        for (let c = 0; c < 3; c++) sum += ((a[i + c] - b[i + c]) / 255) ** 2;
        count += 3;
      }
      return Math.sqrt(sum / count);
    },
    [picture, reference],
  );

for (const [channel, key] of [
  ["lit", "1"],
  ["clay", "6"],
])
  test(`a ${channel} picture of 256 samples matches one of 4096`, async ({ page }, info) => {
    await page.goto(`${address}#/run/${RUN}/result`);
    const render = page.locator(".still").getByRole("button", { name: "Render" });
    await expect(render).toBeVisible({ timeout: 30_000 });
    await page.keyboard.press(key);
    await expect(render).toBeEnabled();
    const reference = await still(page, "4096", false);
    for (const denoise of [false, true]) {
      const error = await difference(page, await still(page, "256", denoise), reference);
      const what = denoise ? "without the remaining noise" : "as traced";
      info.annotations.push({ type: what, description: error.toFixed(4) });
      console.log(`${channel}, ${what}: ${error.toFixed(4)}`);
      expect(error).toBeLessThan(THRESHOLD);
    }
  });
