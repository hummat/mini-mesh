/// <reference types="node" />
import { execFileSync, spawn } from "node:child_process";
import { cpSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { createServer } from "node:net";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { expect, test } from "@playwright/test";

const REPO = resolve(import.meta.dirname, "../../../..");
const MESH = resolve(REPO, "viewer/fixture/data/statue/train/statue/neus-facto/run/mesh.clean.glb");

/** A scan NAME below ROOT whose finished model, trained as EXPERIMENT, is the fixture's, compressed by glTF
 * Transform's COMMAND. */
function scan(root: string, name: string, command: "draco" | "meshopt", experiment = name): void {
  const run = join(root, name, "train", experiment, "neus-grid", "run");
  mkdirSync(run, { recursive: true });
  mkdirSync(join(root, name, ".mini-mesh"), { recursive: true });
  writeFileSync(join(run, "config.yml"), "method_name: neus-grid\n");
  cpSync(MESH, join(run, "mesh.glb"));
  const tool = resolve(import.meta.dirname, "../../node_modules/.bin/gltf-transform");
  execFileSync(tool, [command, join(run, "mesh.glb"), join(run, "mesh.clean.glb")]);
  rmSync(join(run, "mesh.glb"));
}

test("compressed models open, only Draco fetches its decoder, and a scan's results switch", async ({
  page,
}) => {
  const root = mkdtempSync(join(tmpdir(), "mini-mesh-draco-"));
  scan(root, "packed", "meshopt");
  const env = { ...process.env, XDG_CACHE_HOME: join(root, "cache"), XDG_STATE_HOME: join(root, "state") };
  const probe = createServer();
  await new Promise<void>((done) => probe.listen(0, "127.0.0.1", done));
  const { port } = probe.address() as { port: number };
  await new Promise((done) => probe.close(done));
  const command = ["run", "mini-mesh-viewer", "--root", root, "--port", String(port)];
  const service = spawn("uv", command, { cwd: REPO, env, stdio: ["ignore", "pipe", "inherit"] });
  const problems: string[] = [];
  const decoder: string[] = [];
  page.on("console", (m) => m.type() === "error" && problems.push(m.text()));
  page.on("pageerror", (e) => problems.push(e.message));
  page.on("request", (r) => r.url().includes("draco") && decoder.push(r.url()));
  try {
    const address = await new Promise<string>((found) =>
      service.stdout.on("data", (text) => {
        const url = /http:\S+token=\S+/.exec(String(text))?.[0];
        if (url) found(url);
      }),
    );
    await page.goto(address);
    await expect(page).not.toHaveURL(/token=/); // signed in
    const open = async (name: string) => {
      await page.goto(`${new URL(address).origin}/#/`);
      await page.getByRole("main").getByRole("link", { name }).click();
      await expect(page.locator(".viewport")).toBeVisible();
      await expect(page.getByText(/^[\d,]+ triangles$/)).toBeVisible();
      await expect(page.locator(".cover .notice")).toHaveCount(0);
    };
    await open("packed");
    expect(decoder).toEqual([]);
    // Only now: the gallery draws a picture of every scan it lists.
    scan(root, "squeezed", "draco");
    await open("squeezed");
    expect(decoder).not.toEqual([]);
    // From one result to another of the same scan, without a detour over another scan.
    scan(root, "packed", "meshopt", "again");
    await page.goto(`${new URL(address).origin}/#/`);
    await page.getByRole("button", { name: "All 2 results" }).click();
    await page.getByRole("main").getByRole("link", { name: "packed, again" }).click();
    const shown = page.locator("button[aria-current=true]", { hasText: "mesh.clean.glb" });
    await expect(shown).toContainText("again / neus-grid");
    await page.locator('a.scan[aria-label^="packed,"]:not([aria-label*="again"])').click();
    await expect(shown).toContainText("packed / neus-grid");
    expect(problems).toEqual([]);
  } finally {
    service.kill("SIGTERM");
    await new Promise((gone) => service.once("exit", gone));
    rmSync(root, { recursive: true, force: true });
  }
});
