/// <reference types="node" />
import { execFileSync } from "node:child_process";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";

const REPO = resolve(import.meta.dirname, "../../../..");
const OUT = resolve(import.meta.dirname, "../../test-results/exports");
const STATUE = "viewer/fixture/data/statue";
const COMPARISON = "viewer/fixture/data/comparison";

const EXPORTS = {
  dataset: [STATUE, "--mode", "preview"],
  run: [`${STATUE}/.mini-mesh/runs/20261221T120000Z-0f1c7e5a`, "--with-gt", "--mode", "preview"],
  comparison: [COMPARISON, "--with-gt", "--mode", "preview"],
  original: [COMPARISON, "--with-gt"],
};

export const pageOf = (name: keyof typeof EXPORTS) => pathToFileURL(`${OUT}/${name}.html`).href;

/** Write the recorded fixture as pages, with the command a user would type. */
export default function setup(): void {
  mkdirSync(OUT, { recursive: true });
  for (const [name, args] of Object.entries(EXPORTS))
    execFileSync("uv", ["run", "mini-mesh-viewer", "export", ...args, "-o", `${OUT}/${name}.html`], {
      cwd: REPO,
      stdio: "inherit",
    });
}

/** The page NAME with every mesh changed to take its pictures from ADDRESS. */
export function pageNaming(name: keyof typeof EXPORTS, address: string): string {
  const page = readFileSync(`${OUT}/${name}.html`, "utf8").replace(
    /(<script [^>]*\.glb">)([^<]+)/g,
    (_, tag: string, text: string) =>
      tag + withPictures(Buffer.from(text, "base64"), address).toString("base64"),
  );
  const out = `${OUT}/${name}-outside.html`;
  writeFileSync(out, page);
  return pathToFileURL(out).href;
}

function withPictures(glb: Buffer, uri: string): Buffer {
  const end = 20 + glb.readUInt32LE(12);
  const doc = JSON.parse(glb.toString("utf8", 20, end));
  doc.images = [{ uri }];
  doc.textures = [{ source: 0 }];
  doc.materials = [{ pbrMetallicRoughness: { baseColorTexture: { index: 0 } } }];
  for (const mesh of doc.meshes) for (const primitive of mesh.primitives) primitive.material = 0;
  const text = Buffer.from(JSON.stringify(doc));
  const json = Buffer.concat([text, Buffer.alloc(-text.length & 3, " ")]);
  const head = Buffer.from(glb.subarray(0, 20));
  head.writeUInt32LE(20 + json.length + glb.length - end, 8);
  head.writeUInt32LE(json.length, 12);
  return Buffer.concat([head, json, glb.subarray(end)]);
}
