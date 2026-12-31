/// <reference types="node" />
import { type ChildProcess, spawn } from "node:child_process";
import { createServer } from "node:net";
import { resolve } from "node:path";
import { test as base, expect, type Page } from "@playwright/test";

const REPO = resolve(import.meta.dirname, "../../../..");

/** The web service with a pipeline that pretends to train. */
class Service {
  /** The start-up addresses it printed, the newest last. */
  readonly addresses: string[] = [];
  private readonly process: ChildProcess;

  constructor(port: number, args: string[]) {
    const command = ["run", "python", "viewer/fixture/live.py", "--port", String(port), ...args];
    this.process = spawn("uv", command, { cwd: REPO, stdio: ["ignore", "pipe", "inherit"] });
    this.process.stdout!.on("data", (text) => {
      this.addresses.push(...(String(text).match(/http:\S+token=\S+/g) ?? []));
    });
  }

  async opened(count = 1): Promise<string> {
    await expect.poll(() => this.addresses.length).toBeGreaterThanOrEqual(count);
    return this.addresses[count - 1];
  }

  /** Start the web service anew; the training goes on. */
  restart = () => this.process.kill("SIGHUP");

  async stop(): Promise<void> {
    const gone = new Promise((done) => this.process.once("exit", done));
    this.process.kill("SIGTERM");
    await gone;
  }
}

async function freePort(): Promise<number> {
  const server = createServer();
  await new Promise<void>((done) => server.listen(0, "127.0.0.1", done));
  const { port } = server.address() as { port: number };
  await new Promise((done) => server.close(done));
  return port;
}

const test = base.extend<{ args: string[]; service: Service }>({
  args: [[], { option: true }],
  service: async ({ args }, use) => {
    const service = new Service(await freePort(), args);
    await use(service);
    await service.stop();
  },
});

/** Start a run and open its Train view. */
async function train(page: Page, service: Service): Promise<void> {
  const address = new URL(await service.opened());
  // This also gives the page its session cookie.
  const session = await (await page.request.get(`${address.origin}/api/session${address.search}`)).json();
  const answer = await page.request.post(`${address.origin}/api/runs`, {
    headers: { "X-CSRF-Token": session.csrf, Origin: address.origin },
    data: { input: "statue/images", root: session.roots[0].label, mode: "local", preset: "object" },
  });
  const { run } = await answer.json();
  await page.goto(`${address.origin}/#/run/${run}/train`);
}

/** Open PATH of the service, signed in. */
async function open(page: Page, service: Service, path: string): Promise<void> {
  const address = new URL(await service.opened());
  await page.goto(address.href);
  await expect(page).not.toHaveURL(/token=/);
  await page.goto(`${address.origin}/${path}`);
}

/** The scene while a picture of the field, or the coarse surface, is on show. */
const field = (page: Page) => page.locator("[data-shows=picture]");
const surface = (page: Page) => page.locator("[data-shows=shape]");

/** Whether the coloured box is in the scene. */
async function showsBox(page: Page): Promise<boolean> {
  const stage = page.getByRole("region", { name: "The object in training" });
  const png = (await stage.screenshot()).toString("base64");
  return page.evaluate(async (data) => {
    const image = await createImageBitmap(await (await fetch(`data:image/png;base64,${data}`)).blob());
    const context = new OffscreenCanvas(image.width, image.height).getContext("2d")!;
    context.drawImage(image, 0, 0);
    // Between the label and the axes, which have colours of their own.
    const [w, h] = [Math.round(image.width / 4), Math.round(image.height / 1.5)];
    const pixels = context.getImageData(w, 0, 2 * w, h).data;
    let coloured = 0;
    for (let i = 0; i < pixels.length; i += 4) if (Math.abs(pixels[i] - pixels[i + 2]) > 60) coloured++;
    return coloured > 1000;
  }, png);
}

/** The training step of the picture on show. */
async function shownStep(page: Page): Promise<number> {
  const text = await page.getByText(/^Step [\d,]+/).innerText();
  return Number(/^Step ([\d,]+)/.exec(text)![1].replace(",", ""));
}

test.describe("a short training", () => {
  test.use({ args: ["--seconds", "25"] });

  test("is followed to its end without a reload", async ({ page, service }) => {
    await train(page, service);
    await expect(page.getByRole("group", { name: "PSNR" })).toBeVisible();
    await page.getByRole("button", { name: "Test photo" }).click();
    const evaluation = page.getByRole("img", { name: /^Evaluation at step/ });
    await expect(evaluation).toBeVisible();
    await expect(page.getByRole("button", { name: "Live" })).toHaveCount(0, { timeout: 60_000 });
    await expect(evaluation).toHaveAttribute("alt", /step 10,000/);
    await page.getByRole("slider", { name: "Step" }).press("Home");
    await expect(evaluation).toHaveAttribute("alt", /step 2,500/);
  });
});

test("the preview follows the view, with the newest weights", async ({ page, service }) => {
  await train(page, service);
  await expect.poll(() => field(page).count()).toBe(1);
  await expect.poll(() => showsBox(page)).toBe(true);
  const stage = page.getByRole("region", { name: "The object in training" });
  const before = await shownStep(page);
  const box = (await stage.boundingBox())!;
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
  await page.mouse.down();
  await page.mouse.move(box.x + box.width / 2 + 90, box.y + box.height / 2, { steps: 4 });
  await expect(surface(page)).toBeVisible(); // an old picture never lies over a view that moved
  await expect.poll(() => showsBox(page)).toBe(true);
  await page.mouse.up();
  await expect(field(page)).toBeVisible();
  await expect.poll(() => shownStep(page)).toBeGreaterThan(before);
});

test("a view at rest keeps its picture and asks for it once", async ({ page, service }) => {
  let asked = 0;
  page.on("websocket", (socket) =>
    socket.on("framesent", ({ payload }) => {
      if (String(payload).includes('"field.camera"')) asked++;
    }),
  );
  await train(page, service);
  await expect(field(page)).toBeVisible();
  const [first, before] = [await shownStep(page), asked];
  await expect.poll(() => shownStep(page)).toBeGreaterThan(first + 150);
  expect(asked).toBe(before);
});

test("another channel is shown at once, without a word to the trainer", async ({ page, service }) => {
  let settings = 0;
  page.on("websocket", (socket) =>
    socket.on("framesent", ({ payload }) => {
      if (String(payload).includes('"field.settings"')) settings++;
    }),
  );
  await train(page, service);
  await expect(field(page)).toBeVisible();
  await expect.poll(() => showsBox(page)).toBe(true);
  await page.getByRole("button", { name: "Opacity" }).click();
  await expect.poll(() => showsBox(page)).toBe(false); // the object is white, all over
  expect(settings).toBe(1);
});

test.describe("a trainer that sends pictures alone", () => {
  test.use({ args: ["--no-shapes"] });

  test("is held for a full picture, then goes on training", async ({ page, service }) => {
    await train(page, service);
    await expect(field(page)).toBeVisible();
    await expect.poll(() => showsBox(page)).toBe(true);
    await page.getByRole("button", { name: "Hold for a sharp picture" }).click();
    await expect(page.locator("[data-tip*='16 passes']")).toBeVisible();
    const held = await shownStep(page);
    await page.waitForTimeout(1500);
    expect(await shownStep(page)).toBe(held);
    await page.getByRole("button", { name: "Continue training" }).click();
    await expect.poll(() => shownStep(page)).toBeGreaterThan(held);
  });
});

test("a restarted service is picked up again with its new address", async ({ page, context, service }) => {
  await train(page, service);
  await expect(field(page)).toBeVisible();
  const before = await shownStep(page);
  service.restart();
  const address = await service.opened(2);
  await expect(page.getByText("The app was restarted.")).toBeVisible();
  const other = await context.newPage();
  await other.goto(`${address}#/`); // all scans: the running one would take over the preview
  await expect(other.getByRole("link", { name: "statue" }).first()).toBeVisible();
  await expect(page.getByText("The app was restarted.")).toHaveCount(0);
  await expect.poll(() => shownStep(page)).toBeGreaterThan(before + 100);
});

test("no picture is asked for while the page or the field is out of sight", async ({ page, service }) => {
  let open = 0;
  let commands = 0;
  page.on("websocket", (socket) => {
    open++;
    socket.on("close", () => open--);
    socket.on("framesent", () => commands++);
  });
  const show = (hidden: boolean) =>
    page.evaluate((value) => {
      Object.defineProperty(document, "hidden", { configurable: true, get: () => value });
      document.dispatchEvent(new Event("visibilitychange"));
    }, hidden);
  const expectSilence = async () => {
    await expect.poll(() => open).toBe(0);
    const sent = commands;
    await page.waitForTimeout(1500);
    expect([open, commands]).toEqual([0, sent]);
  };
  await train(page, service);
  await expect(field(page)).toBeVisible();
  await show(true);
  await expectSilence();
  const sent = commands;
  await show(false);
  await expect.poll(() => commands).toBeGreaterThan(sent + 5);
  await page.click("[data-view=sfm]");
  await expectSilence();
});

test.describe("a model that turns black", () => {
  test.use({ args: ["--no-shapes", "--black-from", "1000"] });

  test("gives way to the points on the usual ground", async ({ page, service }) => {
    await train(page, service);
    await expect(field(page)).toBeVisible();
    await expect(page.locator("[data-shows]")).toHaveAttribute("style", /background/);
    await expect(page.getByText(/shows nothing from here yet/)).toBeVisible();
    await expect(field(page)).toHaveCount(0);
    await expect(page.locator("[data-shows]")).not.toHaveAttribute("style", /background: \S/);
  });
});

test.describe("a trainer without the live hook", () => {
  test.use({ args: ["--no-hook"] });

  test("shows its output and says why there is no more", async ({ page, service }) => {
    await train(page, service);
    await expect(page.getByText(/No curves or previews yet/)).toBeVisible();
    await page.getByRole("button", { name: "Log", exact: true }).click();
    await expect(page.getByLabel("Console output")).toContainText(/step \d+/);
  });
});

test("splats from during a training are shown at the chosen step", async ({ page, service }) => {
  // The recorded training made meshes; the dataset's exported splats stand in for them.
  const RUN = "20261221T120000Z-0f1c7e5a";
  await page.route(`**/api/runs/${RUN}*`, async (route) => {
    const response = await route.fetch();
    const body = (await response.text()).replaceAll('"mesh_snapshot"', '"splat_snapshot"');
    await route.fulfill({ response, body });
  });
  const path = `${REPO}/viewer/fixture/data/statue/train/statue/splatfacto/run/splat.ply`;
  await page.route("**/artifacts/**/mesh_*.ply", (route) => route.fulfill({ path }));
  const address = new URL(await service.opened());
  await page.request.get(`${address.origin}/api/session${address.search}`);
  await page.goto(`${address.origin}/#/run/${RUN}/train`);
  await page.getByRole("button", { name: "Splats" }).click();
  const stage = page.getByRole("region", { name: "The splats in training" });
  await expect(stage.locator("canvas")).toBeVisible();
  await expect(stage).toHaveText("");
  await page.getByRole("slider", { name: "Step" }).press("ArrowLeft");
  await expect(page.getByText("Step 5,000")).toBeVisible();
  await expect(stage).toHaveText("");
});

test("a scan starts from a preset, and shows and resets what differs from its preset", async ({
  page,
  service,
}) => {
  await open(page, service, "#/new");
  await page.getByRole("button", { name: "Browse folders" }).click();
  const browser = page.locator(".browser");
  await browser.getByRole("button", { name: "statue" }).click();
  await browser.getByRole("button", { name: /^images\b/ }).click();
  const command = page.getByLabel("Command");
  await expect(command).toContainText("--preset object ");
  await page.getByRole("radio", { name: "Finest detail" }).check();
  await expect(command).toContainText("--preset object-best");

  await page.keyboard.press("Control+k");
  await page.keyboard.type("triangles");
  await page.keyboard.press("Enter");
  const faces = page.getByLabel("Triangles", { exact: true });
  await expect(faces).toBeFocused();
  await faces.fill("9000");
  await faces.press("Tab");
  const row = page.locator(".row.set");
  await expect(row).toHaveCount(1);
  await expect(command).toContainText("--target-num-faces 9000");
  await row.getByRole("button", { name: "Reset" }).click();
  await expect(row).toHaveCount(0);
  await expect(command).not.toContainText("--target-num-faces");

  await page.locator("summary").getByText("Run", { exact: true }).click();
  await page.getByRole("button", { name: "Local tools" }).click();
  await expect(command).toContainText("scripts/run.sh");
  await page.getByRole("button", { name: "Start", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Training the shape" })).toBeVisible();
});

test("a model from one photo keeps what was typed through a poll that fails", async ({ page, service }) => {
  const price = { title: "a model", notice: "made up", unit: "run", usd: 0.5 };
  const prices = { drawing: price, model: price, key: "KEY", key_page: "", key_set: true };
  let polls = 0;
  let down = false;
  await page.route("**/api/photo", (route) => route.fulfill({ json: { prices, projects: [] } }));
  await page.route("**/api/photo/root/rider", (route) => {
    polls++;
    if (down) return route.fulfill({ status: 503, json: { detail: "The service is busy." } });
    const view = { side: "front", origin: "given", state: "accepted", picture: null, masked: null };
    // A running job keeps the page asking.
    const job = { running: true, step: "mask", log: "", error: null };
    return route.fulfill({
      json: { root: "root", name: "rider", job, views: [view], to_draw: 3, can_redraw: true, models: [] },
    });
  });
  await open(page, service, "#/one/root/rider");
  const base = page.getByLabel("Base diameter (mm)");
  await base.fill("40");
  // The redraw is off until asked for, and the price on the button includes it.
  const sharper = page.getByRole("checkbox", { name: /Redraw the photo sharper/ });
  await expect(sharper).not.toBeChecked();
  await expect(page.getByRole("button", { name: "Draw 3 sides for $1.50" })).toBeVisible();
  await sharper.check();
  await expect(page.getByRole("button", { name: "Draw 4 pictures for $2.00" })).toBeVisible();

  down = true;
  await expect(page.getByText("Trying again")).toBeVisible();
  await expect(base).toHaveValue("40");

  down = false;
  const asked = polls;
  await expect.poll(() => polls).toBeGreaterThan(asked);
  await expect(page.getByText("Trying again")).toBeHidden();
  await expect(base).toHaveValue("40");
  await expect(sharper).toBeChecked();
});

test.describe("the gallery", () => {
  test.use({ args: ["--gallery"] });

  test("lists what was made, says how, and offers it for another run", async ({ page, service }) => {
    await open(page, service, "#/");
    const cards = page.getByRole("article");
    await expect(cards.filter({ hasText: "All 4 results" })).toHaveCount(1); // the statue's best stands for all
    await page.getByRole("button", { name: "All 4 results" }).click();
    const statue = page.getByRole("region", { name: "statue" });
    await expect(statue.getByRole("article")).toHaveCount(4);
    await expect(page.getByRole("link", { name: /unscanned.*Not scanned yet/ })).toBeVisible();

    await page.getByRole("button", { name: /^Unfinished/ }).click();
    await expect(page.getByRole("article")).toHaveCount(1);
    await expect(page.getByRole("article").getByText("Failed at Shape")).toBeVisible();
    await page.getByRole("button", { name: /^Generated/ }).click();
    await expect(page.getByRole("article")).toHaveCount(1);
    await page.getByRole("button", { name: "How rider was made" }).click();
    await expect(page.getByRole("row", { name: /^Generator/ })).toContainText("Tripo");
    await expect(page.getByText("Parts no picture shows are invented")).toBeVisible();
    await page.getByRole("button", { name: /^All/ }).click();

    await page.getByRole("button", { name: "How mesh.glb was made" }).click();
    await expect(page.getByText("were not recorded")).toBeVisible();
    await page.getByRole("button", { name: "How statue-b was made" }).click();
    const details = page.getByRole("group", { name: "How statue-b was made" });
    await expect(details.getByRole("row", { name: /^Triangles/ })).toContainText("20000 preset: 0");
    await details.getByRole("link", { name: "Run again with changes" }).click();
    await expect(page.getByLabel("Command")).toContainText("--target-num-faces 20000");
    await expect(page.locator(".row.set").filter({ hasText: "Triangles" })).toBeVisible();
  });

  test("shows two results side by side with only the settings that differ", async ({ page, service }) => {
    await open(page, service, "#/");
    await page.getByRole("button", { name: "All 4 results" }).click();
    await page.getByRole("checkbox", { name: "Compare statue-b" }).check();
    // The splat no run of the app made goes by its scan's name.
    await page.getByRole("article").filter({ hasText: "Splats" }).getByRole("checkbox").check();
    await page.getByRole("link", { name: "Compare", exact: true }).click();
    const differ = page.getByRole("table", { name: "Settings that differ" });
    await expect(differ.getByRole("row", { name: /^Training method/ })).toContainText("splatfacto");
    await expect(differ.getByRole("row", { name: /^Triangles/ })).toHaveCount(0);
    await expect(page.getByText(/settings of statue were not recorded/)).toBeVisible();
    await expect(page.locator(".half canvas")).toHaveCount(2);
    await expect(page.getByText("Loading…")).toHaveCount(0);
  });

  test("a finished result gets its picture once", async ({ page, service }) => {
    const stored: string[] = [];
    page.on("request", (r) => r.method() === "PUT" && stored.push(r.url()));
    await open(page, service, "#/");
    const pictures = page.locator(".strip");
    const all = page.getByRole("button", { name: "All 4 results" });
    await all.click();
    await expect(pictures).toHaveCount(4); // two found results, a created one and the run of this machine
    expect(new Set(stored).size).toBe(4);
    await page.reload();
    await all.click();
    await expect(pictures).toHaveCount(4);
    expect(stored).toHaveLength(4);
  });
});

test.describe("removing a scan", () => {
  test.use({ args: ["--gallery"] });

  test("moves it out of the gallery, and Undo brings it back", async ({ page, service }) => {
    await open(page, service, "#/");
    const scan = page.getByRole("link", { name: /^unscanned/ });
    const remove = page.getByRole("button", { name: "Remove unscanned" });

    await remove.press("Enter");
    const question = page.getByRole("dialog", { name: "Remove unscanned?" });
    await expect(question).toContainText("to the .removed folder in data. Nothing is deleted.");
    await question.getByRole("button", { name: "Cancel" }).click();
    await expect(scan).toBeVisible();

    await remove.click();
    await question.getByRole("button", { name: "Remove" }).click();
    await expect(scan).toHaveCount(0);
    const notice = page.getByRole("status").filter({ hasText: "Removed unscanned." });
    await expect(notice).toContainText("data/.removed/unscanned");
    const undo = notice.getByRole("button", { name: "Undo" });
    await expect(undo).toBeFocused();

    await undo.press("Enter");
    await expect(scan).toBeFocused();
    await expect(notice).toHaveCount(0);
  });
});
