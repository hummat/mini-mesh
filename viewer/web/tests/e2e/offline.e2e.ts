import { test as base, expect, type Locator, type Page } from "@playwright/test";
import { pageNaming, pageOf } from "./export";

/** A page that fails its test when it logs an error or asks for anything beyond its own file. */
const test = base.extend({
  page: async ({ page }, use) => {
    const problems: string[] = [];
    page.on("console", (m) => m.type() === "error" && problems.push(m.text()));
    page.on("pageerror", (e) => problems.push(e.message));
    page.on("request", (r) => {
      if (!/^(file|data|blob):/.test(r.url())) problems.push(`requested ${r.url()}`);
    });
    await use(page);
    expect(problems).toEqual([]);
  },
});

/** Orbiting changes the picture only when something is drawn. */
async function expectDrawn(page: Page, stage: Locator): Promise<void> {
  await expect(async () => {
    const before = await stage.screenshot();
    const box = (await stage.boundingBox())!;
    await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
    await page.mouse.down();
    await page.mouse.move(box.x + box.width / 2 + 120, box.y + box.height / 2, { steps: 4 });
    await page.mouse.up();
    await page.waitForTimeout(500);
    expect((await stage.screenshot()).equals(before)).toBe(false);
  }).toPass({ timeout: 40_000 });
}

test("every exported file of a run opens and draws", async ({ page }) => {
  await page.goto(pageOf("run"));
  await page.click("[data-view=result]");
  await page.click("[data-drawer=files]");
  const files = page.locator(".files button");
  await expect(files).not.toHaveCount(0);
  for (const file of await files.all()) {
    await file.click();
    await expect(file).toHaveAttribute("aria-current", "true");
    await expect(page.locator(".clear .notice")).toHaveCount(0);
    await expectDrawn(page, page.locator(".viewport"));
  }
});

test("channel keys change how a mesh is drawn", async ({ page }) => {
  await page.goto(pageOf("run"));
  await page.click("[data-view=result]");
  await page.click("[data-drawer=files]");
  await page.locator(".files button", { hasText: /glb/i }).first().click();
  const stage = page.locator(".viewport");
  await expect(page.locator(".clear .notice")).toHaveCount(0);
  await expectDrawn(page, stage);
  const lit = await stage.screenshot();
  await page.keyboard.press("8");
  await expect(page.locator(".tools summary")).toHaveText("Show: normals");
  await expect(async () => expect((await stage.screenshot()).equals(lit)).toBe(false)).toPass();
});

test("a training shows its curves and its last evaluation image", async ({ page }) => {
  await page.goto(pageOf("run"));
  await page.click("[data-view=train]");
  await page.click("[data-drawer=numbers]");
  await expect(page.getByRole("group", { name: "Loss" }).locator("canvas")).toBeVisible();
  const image = page.getByRole("img", { name: /^Evaluation at step 10,000/ });
  await expect.poll(() => image.evaluate((img: HTMLImageElement) => img.naturalWidth)).toBeGreaterThan(0);
});

test("a pinned drawer stays open at other steps and after a reload", async ({ page }) => {
  await page.goto(pageOf("run"));
  await page.click("[data-view=result]");
  const details = page.getByRole("complementary", { name: "Details" });
  await page.click("[data-drawer=details]");
  await details.getByRole("button", { name: "Keep open" }).click();
  await page.click("[data-drawer=files]");
  await expect(details).toBeVisible();
  await page.click("[data-view=sfm]");
  await expect(page.getByRole("complementary", { name: "Files" })).toHaveCount(0);
  await page.reload();
  await expect(details).toBeVisible();
  await details.getByRole("button", { name: "Close Details" }).click();
  await expect(details).toHaveCount(0);
});

test("the data preview lists the worst frames first and filters them", async ({ page }) => {
  await page.goto(pageOf("dataset"));
  await page.click("[data-view=prep]");
  const names = page.locator(".card:visible .name");
  await expect(names.nth(3)).toBeVisible();
  const all = await names.allInnerTexts();
  expect(all.slice(0, 4).map((n) => n.split(" ")[0])).toEqual(["#00012", "#00004", "#00018", "#00007"]);
  await page.getByRole("button", { name: /^Flagged/ }).click();
  await expect(page.locator(".card:visible .flags:empty")).toHaveCount(0);
  expect(await names.count()).toBeLessThan(all.length);
  await expectDrawn(page, page.locator(".viewport"));
});

test("a comparison draws its panes next to their scores", async ({ page }) => {
  await page.goto(pageOf("comparison"));
  const panes = page.locator(".pane-label:visible");
  await expect(panes.first()).toBeVisible();
  await expect(page.locator(".pane-state")).toHaveCount(0);
  await expect(page.locator(".scores .best").first()).toHaveText(/^[\d.]+$/);
  await expectDrawn(page, page.locator(".panes"));
  const shown = await panes.count();
  await page.locator(".scores input").last().uncheck();
  await expect(panes).toHaveCount(shown - 1);
});

/** How many pixels of STAGE have COLOUR, give or take a step of rounding. */
async function pixels(page: Page, stage: Locator, colour: [number, number, number]): Promise<number> {
  const picture = (await stage.screenshot()).toString("base64");
  return page.evaluate(
    async ([file, wanted]) => {
      const bytes = Uint8Array.from(atob(file), (c) => c.charCodeAt(0));
      const image = await createImageBitmap(new Blob([bytes], { type: "image/png" }));
      const context = new OffscreenCanvas(image.width, image.height).getContext("2d")!;
      context.drawImage(image, 0, 0);
      const { data } = context.getImageData(0, 0, image.width, image.height);
      let found = 0;
      for (let i = 0; i < data.length; i += 4)
        if (wanted.every((value, c) => Math.abs(data[i + c] - value) <= 2)) found++;
      return found;
    },
    [picture, colour] as const,
  );
}

test("the GT error channel colours a mesh by its distance to the ground truth", async ({ page }) => {
  await page.goto(pageOf("original"));
  const [stage, scale] = [page.locator(".panes"), page.getByLabel("Full scale")];
  await expect(page.locator(".pane-label:visible")).toHaveCount(3);
  await page.getByText("Show: lit").click();
  await page.getByRole("button", { name: "GT error" }).click();
  await expect(scale).toBeVisible();
  // One mesh lies on the ground truth, the other is off by 0.3 to 23 mm.
  await scale.fill("0.1");
  await scale.press("Enter");
  await expect.poll(() => pixels(page, stage, [68, 1, 84])).toBeGreaterThan(1000);
  await expect.poll(() => pixels(page, stage, [253, 231, 37])).toBeGreaterThan(1000);
  await scale.fill("1000");
  await scale.press("Enter");
  await expect.poll(() => pixels(page, stage, [253, 231, 37])).toBe(0);
});

test("a compressed comparison says why it has no GT error channel", async ({ page }) => {
  await page.goto(pageOf("comparison"));
  await page.getByText("Show: lit").click();
  await expect(page.getByRole("button", { name: "GT error" })).toBeDisabled();
  await expect(page.getByText("Export at full fidelity")).toBeVisible();
  await page.keyboard.press("9");
  await expect(page.locator(".tools summary")).toHaveText("Show: lit");
});

// The loader logs the refusal, so this one goes without the check for logged errors.
base("a mesh that names an outside address is refused without a request to it", async ({ page }) => {
  const outside: string[] = [];
  page.on("request", (r) => /outside/.test(new URL(r.url()).host) && outside.push(r.url()));
  await page.goto(pageNaming("comparison", "http://outside.example/picture.png"));
  await expect(page.locator(".pane-state", { hasText: "outside.example" }).first()).toBeVisible();
  expect(outside).toEqual([]);
});

test("a lost graphics device can be replaced without reloading the page", async ({ page }) => {
  await page.goto(`${pageOf("run")}?webgl`);
  await page.click("[data-view=result]");
  await expectDrawn(page, page.locator(".viewport"));
  await page.locator(".viewport canvas").evaluate((canvas: HTMLCanvasElement) => {
    canvas.getContext("webgl2")!.getExtension("WEBGL_lose_context")!.loseContext();
  });
  await page.getByRole("button", { name: "Load the view again" }).click();
  await expect(page.locator(".clear .notice")).toHaveCount(0);
  await expectDrawn(page, page.locator(".viewport"));
});
