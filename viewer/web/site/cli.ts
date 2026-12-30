/**
 * Publishes chosen results on the project page. Run from viewer/web:
 *
 *   node site/cli.ts add MODEL.json     take a result into the catalogue (`Entry` below)
 *   node site/cli.ts remove SLUG        take it out again
 *   node site/cli.ts steps STEPS.json   the four pictures of the project page
 *   node site/cli.ts build [--out DIR] [--assets URL]
 *   node site/cli.ts upload REMOTE      bring an rclone folder, e.g. r2:bucket/folder, to what the catalogue lists
 *
 * Models and pictures lie in a store outside git (--store DIR or MINI_MESH_SITE_STORE). `build` links them next to
 * the pages for a look at the site; with --assets the pages load them from that address instead.
 */
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { once } from "node:events";
import { existsSync, mkdirSync, readFileSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { dirname, extname, join, resolve } from "node:path";
import { parseArgs } from "node:util";
import { chromium } from "@playwright/test";
import sharp from "sharp";
import { build as bundle } from "vite";
import { formOf, type Model } from "./catalogue.ts";
import { pages, type Steps } from "./pages.ts";

const HERE = import.meta.dirname;
const WEB = dirname(HERE);
const REPO = resolve(WEB, "../..");
const CATALOGUE = join(HERE, "models.json");
const ORIGIN = "https://hummat.github.io/mini-mesh/";
const VIEWS = 12;
/** Degrees to either side in the preview of a place, which nobody filmed from all round. */
const SWING = 14;
/** The names `hashed` gives, which is all that `upload` may delete. */
const OURS = /^[a-z0-9-]+\.[0-9a-f]{10}\.(glb|sog|mp4|webp|jpg)$/;
const TYPES: Record<string, string> = {
  ".html": "text/html",
  ".js": "text/javascript",
  ".css": "text/css",
  ".webp": "image/webp",
  ".jpg": "image/jpeg",
};

/** What `add` reads: the facts of a model, and where its files are on this machine. */
type Entry = Omit<Model, "file" | "size" | "count" | "poster" | "strip" | "card"> & {
  /** A textured .glb, a .sog, or the .mp4 of a NeRF. */
  path: string;
  /** Reduce the mesh to about so many triangles first. */
  triangles?: number;
};

interface Catalogue {
  stage: string[];
  steps: Steps | null;
  models: Model[];
}

const { values, positionals } = parseArgs({
  allowPositionals: true,
  options: {
    out: { type: "string", default: join(WEB, "site-dist") },
    assets: { type: "string" },
    store: { type: "string", default: process.env.MINI_MESH_SITE_STORE },
  },
});

function store(): string {
  if (!values.store) throw new Error("Name the folder for the models with --store or MINI_MESH_SITE_STORE");
  mkdirSync(values.store, { recursive: true });
  return resolve(values.store);
}

const read = (): Catalogue => JSON.parse(readFileSync(CATALOGUE, "utf8"));
const write = (catalogue: Catalogue) => writeFileSync(CATALOGUE, `${JSON.stringify(catalogue, null, 2)}\n`);

/** Put DATA into the store as NAME with a hash of its content, so that a browser may keep it for good. */
function hashed(name: string, suffix: string, data: Buffer): string {
  const hash = createHash("sha256").update(data).digest("hex").slice(0, 10);
  const file = `${name}.${hash}${suffix}`;
  writeFileSync(join(store(), file), data);
  return file;
}

function meshCopy(entry: Entry, folder: string): string {
  const tool = join(WEB, "node_modules/.bin/gltf-transform");
  let source = resolve(entry.path);
  const triangles = trianglesOf(readFileSync(source));
  if (entry.triangles && entry.triangles < triangles) {
    const [welded, reduced] = [join(folder, "welded.glb"), join(folder, "reduced.glb")];
    execFileSync(tool, ["weld", source, welded], { stdio: "inherit" });
    const ratio = String(entry.triangles / triangles);
    execFileSync(tool, ["simplify", welded, reduced, "--ratio", ratio, "--error", "0.01"], {
      stdio: "inherit",
    });
    source = reduced;
  }
  const small = join(folder, "small.glb");
  execFileSync("uv", ["run", "--frozen", "python", "scripts/web_copy.py", source, "-o", small], {
    cwd: REPO,
    stdio: "inherit",
  });
  return small;
}

function trianglesOf(glb: Buffer): number {
  const { meshes, accessors } = JSON.parse(glb.subarray(20, 20 + glb.readUInt32LE(12)).toString());
  let corners = 0;
  for (const { primitives } of meshes)
    for (const p of primitives) corners += accessors[p.indices ?? p.attributes.POSITION].count;
  return corners / 3;
}

/** A film for the web, without its last frames if they are those of the way back. */
function filmCopy(path: string, folder: string): string {
  const film = join(folder, "film.mp4");
  const shape = "scale=-2:min(1080\\,ih)";
  const options = ["-an", "-vf", shape, "-c:v", "libx264", "-crf", "25", "-pix_fmt", "yuv420p"];
  execFileSync("ffmpeg", ["-v", "error", "-y", "-i", path, ...options, "-movflags", "+faststart", film]);
  return film;
}

const secondsOf = (film: string): number =>
  Number(
    execFileSync("ffprobe", ["-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", film]),
  );

function gaussiansOf(sog: string): number {
  return JSON.parse(execFileSync("unzip", ["-p", sog, "meta.json"]).toString()).count;
}

async function add(path: string): Promise<void> {
  const entry = JSON.parse(readFileSync(path, "utf8")) as Entry;
  const { path: result, triangles: _, inputs, ...facts } = entry;
  if (!/^[a-z0-9]+(-[a-z0-9]+)*$/.test(entry.slug)) throw new Error(`"${entry.slug}" is no slug`);
  const folder = join(tmpdir(), `mini-mesh-site-${process.pid}`);
  mkdirSync(folder, { recursive: true });
  try {
    const [splat, film] = [result.endsWith(".sog"), result.endsWith(".mp4")];
    const small = splat ? resolve(result) : film ? filmCopy(result, folder) : meshCopy(entry, folder);
    const data = readFileSync(small);
    const small640 = async (paths: string[], name: string) => {
      const files: string[] = [];
      for (const [i, path] of paths.entries()) {
        const picture = sharp(path).rotate().resize(640, 640, { fit: "inside" }).webp({ quality: 78 });
        files.push(hashed(`${entry.slug}-${name}-${i + 1}`, ".webp", await picture.toBuffer()));
      }
      return files;
    };
    const { generated } = entry;
    const model: Model = {
      ...facts,
      file: hashed(entry.slug, extname(small), data),
      size: data.length,
      count: splat ? gaussiansOf(small) : film ? secondsOf(small) : trianglesOf(data),
      inputs: await small640(inputs, "input"),
    };
    if (generated?.drawings) {
      const files = await small640(generated.drawings.files, "drawn");
      model.generated = { ...generated, drawings: { ...generated.drawings, files } };
    }
    const catalogue = read();
    const at = catalogue.models.findIndex((m) => m.slug === model.slug);
    if (at < 0) catalogue.models.push(model);
    else catalogue.models[at] = model;
    if (!catalogue.stage.length) catalogue.stage.push(model.slug);
    write(catalogue);
    if (film) await framesOf(model, small);
    else await photograph(model, folder);
    write(catalogue);
    console.log(`${model.slug}: ${(model.size / 1e6).toFixed(1)} MB, ${model.count} triangles or Gaussians`);
  } finally {
    rmSync(folder, { recursive: true, force: true });
  }
}

/** The pictures of a NeRF, taken from its FILM. */
async function framesOf(model: Model, film: string): Promise<void> {
  const at = (share: number) =>
    execFileSync(
      "ffmpeg",
      [
        "-v",
        "error",
        "-ss",
        String(share * model.count),
        "-i",
        film,
        "-frames:v",
        "1",
        "-f",
        "image2",
        "-c:v",
        "png",
        "-",
      ],
      { maxBuffer: 1 << 28 },
    );
  const picture = (share: number, width: number, height: number) =>
    sharp(at(share)).resize(width, height, { fit: "cover" });
  const card = picture(0, 1200, 630).jpeg({ quality: 84 });
  model.card = hashed(`${model.slug}-card`, ".jpg", await card.toBuffer());
  const poster = picture(0, 1200, 900).webp({ quality: 84 });
  model.poster = hashed(`${model.slug}-poster`, ".webp", await poster.toBuffer());
  const views: { input: Buffer; left: number; top: number }[] = [];
  for (let i = 0; i < VIEWS; i++)
    views.push({
      input: await picture(i / VIEWS, 480, 360)
        .png()
        .toBuffer(),
      left: 480 * i,
      top: 0,
    });
  const strip = sharp({
    create: { width: 480 * VIEWS, height: 360, channels: 3, background: "#000" },
  }).composite(views);
  model.strip = hashed(`${model.slug}-strip`, ".webp", await strip.webp({ quality: 78 }).toBuffer());
}

/** Take the pictures of MODEL on its own page, which shows it as visitors see it. */
async function photograph(model: Model, folder: string): Promise<void> {
  const out = join(folder, "site");
  await build(out);
  const server = createServer((request, response) => {
    const { pathname } = new URL(request.url!, "http://localhost");
    const file = join(out, decodeURIComponent(pathname), pathname.endsWith("/") ? "index.html" : "");
    if (!existsSync(file)) return response.writeHead(404).end();
    response.writeHead(200, { "content-type": TYPES[extname(file)] ?? "application/octet-stream" });
    response.end(readFileSync(file));
  });
  await once(server.listen(0, "127.0.0.1"), "listening");
  const address = server.address();
  if (!address || typeof address === "string") throw new Error("The local server has no port");
  const browser = await chromium.launch({
    channel: "chromium",
    args: [
      "--ignore-gpu-blocklist",
      "--enable-unsafe-webgpu",
      "--use-angle=vulkan",
      "--disable-vulkan-surface",
      "--enable-features=Vulkan",
    ],
  });
  try {
    const page = await browser.newPage({ reducedMotion: "reduce" });
    // Chrome on Linux restarts its graphics process at the first request for WebGPU, which takes a WebGL context
    // down with it; and a headless one shows nothing on a WebGPU canvas.
    await page.goto(`http://127.0.0.1:${address.port}/gallery/`);
    await page.evaluate(() => navigator.gpu?.requestAdapter());
    await page.waitForTimeout(1500);
    await page.goto(`http://127.0.0.1:${address.port}/gallery/${model.slug}/?embed&webgl`);
    await page.waitForSelector(".stage[data-ready], .stage[data-failed]", { timeout: 90_000 });
    if (await page.$(".stage[data-failed]")) throw new Error(`${model.slug} did not open in the browser`);
    await page.addStyleTag({ content: ".stage .under { display: none } .stage .clear { margin: 5vh 0 }" });
    const shoot = async (width: number, height: number, degrees = 0) => {
      await page.setViewportSize({ width, height });
      await page.waitForTimeout(100); // the canvas follows the window
      const address = await page.evaluate((d) => window.pictureOfStage(d), degrees);
      return Buffer.from(address.slice(address.indexOf(",") + 1), "base64");
    };
    const card = sharp(await shoot(1200, 630))
      .flatten({ background: model.colour })
      .jpeg({ quality: 84 });
    model.card = hashed(`${model.slug}-card`, ".jpg", await card.toBuffer());
    const poster = await shoot(1200, 900);
    model.poster = hashed(
      `${model.slug}-poster`,
      ".webp",
      await sharp(poster).webp({ quality: 84 }).toBuffer(),
    );
    const place = formOf(model) === "splats";
    const angle = (i: number) => (place ? SWING * ((2 * i) / (VIEWS - 1) - 1) : (360 * i) / VIEWS);
    const width = place ? 480 : 360; // a place fills the card
    const views: { input: Buffer; left: number; top: number }[] = [];
    for (let i = 0; i < VIEWS; i++)
      views.push({ input: await shoot(width, 360, angle(i)), left: width * i, top: 0 });
    const strip = sharp({
      create: { width: width * VIEWS, height: 360, channels: 4, background: { r: 0, g: 0, b: 0, alpha: 0 } },
    }).composite(views);
    model.strip = hashed(`${model.slug}-strip`, ".webp", await strip.webp({ quality: 78 }).toBuffer());
  } finally {
    await browser.close();
    server.close();
  }
}

async function steps(path: string): Promise<void> {
  const given = JSON.parse(readFileSync(path, "utf8")) as Steps;
  const picture = async (name: "photo" | "shape" | "normals" | "model") => {
    const image = sharp(given[name]).resize(800, 1000, { fit: "cover" }).webp({ quality: 82 });
    return hashed(`${given.slug}-step-${name}`, ".webp", await image.toBuffer());
  };
  const made: Steps = {
    slug: given.slug,
    frame: given.frame,
    photo: await picture("photo"),
    shape: await picture("shape"),
    normals: await picture("normals"),
    model: await picture("model"),
  };
  write({ ...read(), steps: made });
}

/** Upload what the catalogue lists to REMOTE, then delete files of models that were taken out. */
function upload(remote: string): void {
  const { models, steps: four } = read();
  const listed = new Set(
    [
      ...models.flatMap((m) => [
        m.file,
        m.poster,
        m.strip,
        m.card,
        ...m.inputs,
        ...(m.generated?.drawings?.files ?? []),
      ]),
      ...(four ? [four.photo, four.shape, four.normals, four.model] : []),
    ].filter((file) => file !== undefined),
  );
  const names = join(tmpdir(), `mini-mesh-site-${process.pid}.txt`);
  writeFileSync(names, [...listed].join("\n"));
  try {
    const forever = "Cache-Control: public, max-age=31536000, immutable";
    execFileSync(
      "rclone",
      ["copy", store(), remote, "--files-from", names, "--header-upload", forever, "--progress"],
      { stdio: "inherit" },
    );
  } finally {
    rmSync(names);
  }
  const there = execFileSync("rclone", ["lsf", "--files-only", remote]).toString().trim().split("\n");
  for (const file of there.filter((name) => OURS.test(name) && !listed.has(name)))
    execFileSync("rclone", ["deletefile", `${remote}/${file}`], { stdio: "inherit" });
}

/** Write the site to OUT, which is emptied first. */
async function build(out: string, assets?: string): Promise<void> {
  const { stage, steps: four, models } = read();
  const result = await bundle({
    configFile: false,
    root: HERE,
    base: "./",
    logLevel: "warn",
    publicDir: false,
    build: {
      target: "es2023",
      outDir: out,
      emptyOutDir: true,
      chunkSizeWarningLimit: 4000,
      license: { fileName: "licenses.md" },
      rolldownOptions: { input: join(HERE, "client.ts") },
    },
  });
  if (!("output" in result)) throw new Error("vite returned no single build");
  const entry = result.output.find((file) => file.type === "chunk" && file.isEntry)!;
  const styles = result.output.filter((file) => file.fileName.endsWith(".css")).map((file) => file.fileName);
  const site = { origin: ORIGIN, assets: assets ?? "models/", script: entry.fileName, styles, models, stage };
  for (const [path, html] of pages(site, four)) {
    mkdirSync(dirname(join(out, path)), { recursive: true });
    writeFileSync(join(out, path), html);
  }
  writeFileSync(join(out, ".nojekyll"), "");
  if (!assets) symlinkSync(store(), join(out, "models"));
}

const [command, argument] = positionals;
if (command === "add" && argument) await add(argument);
else if (command === "steps" && argument) await steps(argument);
else if (command === "upload" && argument) upload(argument);
else if (command === "remove" && argument) {
  const catalogue = read();
  if (!catalogue.models.some((m) => m.slug === argument)) throw new Error(`There is no model "${argument}"`);
  catalogue.models = catalogue.models.filter((m) => m.slug !== argument);
  catalogue.stage = catalogue.stage.filter((slug) => slug !== argument);
  if (catalogue.steps?.slug === argument) catalogue.steps = null;
  write(catalogue);
} else if (command === "build") {
  await build(resolve(values.out), values.assets);
  console.log(`Wrote ${values.out}`);
} else
  throw new Error(
    "Usage: node site/cli.ts add MODEL.json | remove SLUG | steps STEPS.json | build | upload REMOTE",
  );
