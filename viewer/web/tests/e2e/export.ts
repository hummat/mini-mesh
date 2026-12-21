/// <reference types="node" />
import { execFileSync } from "node:child_process";
import { mkdirSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";

const REPO = resolve(import.meta.dirname, "../../../..");
const OUT = resolve(import.meta.dirname, "../../test-results/exports");
const STATUE = "viewer/fixture/data/statue";

const EXPORTS = {
  dataset: [STATUE],
  run: [`${STATUE}/.mini-mesh/runs/20261221T120000Z-0f1c7e5a`, "--with-gt"],
  comparison: ["viewer/fixture/data/comparison", "--with-gt"],
};

export const pageOf = (name: keyof typeof EXPORTS) => pathToFileURL(`${OUT}/${name}.html`).href;

/** Write the recorded fixture as pages, with the command a user would type. */
export default function setup(): void {
  mkdirSync(OUT, { recursive: true });
  for (const [name, args] of Object.entries(EXPORTS))
    execFileSync(
      "uv",
      ["run", "mini-mesh-viewer", "export", ...args, "--mode", "preview", "-o", `${OUT}/${name}.html`],
      { cwd: REPO, stdio: "inherit" },
    );
}
