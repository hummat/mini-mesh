import { FORMS, type Form, formIcon } from "../src/ui/forms.ts";
import { formOf, isSplat, type Model, versionsOf } from "./catalogue.ts";

const GITHUB = "https://github.com/hummat/mini-mesh";
const DOCS = `${GITHUB}/blob/main/docs`;

export interface Site {
  /** Where the site is served, with a slash at the end. */
  origin: string;
  /** Where the models are served, with a slash at the end. */
  assets: string;
  script: string;
  styles: string[];
  models: Model[];
  /** Slugs of the models on the project page's stage, the first one open. */
  stage: string[];
}

const ESCAPES: Record<string, string> = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" };
const esc = (text: string) => text.replace(/[&<>"]/g, (c) => ESCAPES[c]);
const number = (value: number) => value.toLocaleString("en");
const megabytes = (size: number) => `${(size / 1e6).toFixed(1)} MB`;

const label = (form: Form) => `<span class="form">${formIcon(form)}${FORMS[form].name}</span>`;

function counted(model: Model): string {
  if (formOf(model) === "nerf") return `film of ${Math.round(model.count)} seconds along the filmed path`;
  const rounded = Number(model.count.toPrecision(2));
  return `${number(rounded)} ${isSplat(model) ? "Gaussians" : "triangles"}`;
}

const SOURCES = { video: "video frames", photos: "photos", renders: "rendered pictures" };
const source = (model: Model) =>
  `${model.generated ? "Generated from " : ""}${model.pictures} ${SOURCES[model.source]}`;

interface Page {
  title: string;
  about: string;
  /** Path below the site's address, with a slash at the end; empty for the project page. */
  path: string;
  image?: string;
  body: string;
}

function layout(site: Site, page: Page): string {
  const root = "../".repeat(page.path.split("/").length - 1) || "./";
  const image = page.image && new URL(site.assets + page.image, site.origin).href;
  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>${esc(page.title)}</title>
<meta name="description" content="${esc(page.about)}">
<link rel="canonical" href="${site.origin}${page.path}">
<meta property="og:type" content="website">
<meta property="og:site_name" content="mini-mesh">
<meta property="og:title" content="${esc(page.title)}">
<meta property="og:description" content="${esc(page.about)}">
<meta property="og:url" content="${site.origin}${page.path}">
${image ? `<meta property="og:image" content="${image}">\n<meta property="og:image:width" content="1200">\n<meta property="og:image:height" content="630">\n<meta name="twitter:card" content="summary_large_image">` : ""}
<link rel="icon" href="data:,">
${site.styles.map((href) => `<link rel="stylesheet" href="${root}${href}">`).join("\n")}
<script type="module" src="${root}${site.script}"></script>
</head>
<body data-root="${root}" data-assets="${/^https?:/.test(site.assets) ? site.assets : root + site.assets}">
${page.body.replaceAll("%root%", root).replaceAll("%assets%", /^https?:/.test(site.assets) ? site.assets : root + site.assets)}
</body>
</html>
`;
}

const nav = (here: "home" | "gallery" | "model") => `<nav class="top" aria-label="Site">
<a class="name" href="%root%">mini-mesh</a>
<a href="%root%gallery/"${here === "gallery" ? ' aria-current="page"' : ""}>Gallery</a>
<a href="%root%#start">Quick start</a>
<a href="${GITHUB}">GitHub</a>
</nav>`;

const stageData = (models: Model[]) =>
  `<script type="application/json" id="models">${JSON.stringify(models).replaceAll("<", "\\u003c")}</script>`;

const stageParts = (model: Model) => `<div class="clear"></div>
<div class="view"><img class="poster" src="${model.poster ? `%assets%${model.poster}` : "data:,"}" alt="${esc(model.title)}"></div>
<p class="status" role="status" hidden><span>Loading the model</span> <progress max="1" value="0" aria-label="Loading"></progress></p>`;

const modes = `<div class="modes" role="group" aria-label="Show">
<button type="button" data-channel="lit" aria-pressed="true">Colour</button>
<button type="button" data-channel="clay" aria-pressed="false">Shape</button>
<button type="button" data-channel="normals" aria-pressed="false">Normals</button>
<button type="button" data-channel="wire" aria-pressed="false">Wireframe</button>
</div>
<label class="backdrop">Backdrop <select>
<option value="">Plain</option>
<option value="photostudio">Photo studio</option>
<option value="outdoor">Outdoors</option>
</select></label>
<div class="modes" role="group" aria-label="Zoom" title="Click the model, then use the wheel">
<button type="button" data-zoom="1.25" aria-label="Zoom out">−</button>
<button type="button" data-zoom="0.8" aria-label="Zoom in">+</button>
<button type="button" class="help" aria-label="Keys and mouse">?</button>
</div>
<dialog id="keys" aria-labelledby="keys-title">
<h2 id="keys-title">Keys and mouse</h2>
<table>
<tr><th>Turn</th><td>drag, or <kbd>←</kbd> <kbd>→</kbd> <kbd>↑</kbd> <kbd>↓</kbd></td></tr>
<tr><th>Move</th><td>drag with the right button, or <kbd>Shift</kbd> and an arrow</td></tr>
<tr><th>Zoom</th><td>click the model, then the wheel, or <kbd>+</kbd> <kbd>−</kbd></td></tr>
<tr><th>First view</th><td><kbd>.</kbd></td></tr>
<tr><th>Colour, shape, normals, wireframe</th><td><kbd>1</kbd> <kbd>2</kbd> <kbd>3</kbd> <kbd>4</kbd></td></tr>
<tr><th>Previous and next model</th><td><kbd>[</kbd> <kbd>]</kbd></td></tr>
</table>
<form method="dialog"><button>Close</button></form>
</dialog>`;

const footer = `<footer>
<p>mini-mesh is <a href="${GITHUB}/blob/main/LICENSE">MIT licensed</a>; the parts it runs have <a href="${DOCS}/licences.md">their own terms</a>.
It builds on <a href="https://github.com/autonomousvision/sdfstudio">SDFStudio</a>, <a href="https://github.com/nerfstudio-project/nerfstudio">nerfstudio</a>, <a href="https://colmap.github.io">COLMAP</a>, <a href="https://github.com/colmap/glomap">GLOMAP</a>, <a href="https://github.com/cvg/Hierarchical-Localization">HLoc</a> and <a href="https://vggsfm.github.io">VGGSfM</a>.</p>
<p>Made by <a href="https://hummat.com">Matthias Humt</a></p>
</footer>`;

/** The pictures of the model that the slider lays over the photo, with what each one shows. */
const LOOKS = {
  model: { name: "Colour", about: "The finished model with its colour." },
  shape: { name: "Shape", about: "The shape alone." },
  normals: { name: "Normals", about: "The direction the surface faces, as a colour." },
  wire: { name: "Wireframe", about: "The triangles the surface is made of." },
} as const;
export type StepName = "photo" | keyof typeof LOOKS;
export const STEP_NAMES: StepName[] = ["photo", "model", "shape", "normals", "wire"];

/** Pictures of one object through the camera of one photo; `cli.ts steps` makes them. */
export interface Steps extends Record<StepName, string> {
  slug: string;
  frame: string;
}

function home(site: Site, steps: Steps | null): string {
  const models = site.stage.map((slug) => site.models.find((m) => m.slug === slug)!);
  const [first] = models;
  const names = models
    .map(
      (m, i) =>
        `<li><a href="%root%gallery/${m.slug}/" data-slug="${m.slug}" data-facts="${source(m)}, ${counted(m)}"${i ? "" : " aria-current"}>${esc(m.title)}</a></li>`,
    )
    .join("\n");
  const made = steps && site.models.find((m) => m.slug === steps.slug)!;
  const looks = Object.entries(LOOKS) as [keyof typeof LOOKS, (typeof LOOKS)[keyof typeof LOOKS]][];
  const picture = (file: string, alt: string) =>
    `<img src="%assets%${file}" alt="${esc(alt)}" loading="lazy" width="800" height="1000">`;
  const body = `<header class="stage" style="--stage: ${first.colour}">
${stageParts(first)}
${nav("home")}
<div class="side">
<h1>Turn a video into a 3D&nbsp;model</h1>
<p>Film an object or a place with your phone. mini-mesh makes a textured model of it, on your own graphics card.</p>
<ul class="names">
${names}
</ul>
<p><a href="%root%gallery/">All ${site.models.length} models</a></p>
</div>
<div class="under"><a class="facts" href="%root%gallery/${first.slug}/">${esc(first.title)}</a>
${modes}</div>
</header>
${stageData(models)}
<main>
${
  steps && made
    ? `<section class="steps">
<div>
<h2>From ${source(made)} to the finished model</h2>
<p>mini-mesh works out where each frame was taken, trains a surface to match all of them, and bakes their colour onto it. Drag the edge to compare frame ${steps.frame} of the video with the model, seen by the same camera.</p>
<div class="modes" role="group" aria-label="Show the model's">
${looks.map(([key, { name }], i) => `<button type="button" value="${key}" aria-pressed="${i === 0}">${name}</button>`).join("\n")}
</div>
${looks.map(([key, { about }], i) => `<p data-step="${key}"${i ? " hidden" : ""}>${about}</p>`).join("\n")}
</div>
<div class="slider">
${picture(steps.photo, `Frame ${steps.frame} of the video: ${made.title.toLowerCase()}`)}
<div class="over">
${looks.map(([key, { about }], i) => `<div data-step="${key}"${i ? " hidden" : ""}>${picture(steps[key], about)}</div>`).join("\n")}
</div>
<input type="range" min="0" max="100" value="50" step="0.5" aria-label="How much of the photo shows, in percent">
</div>
</section>`
    : ""
}
<section class="what">
<h2>What you can make</h2>
<dl>
<div><dt><a href="%root%gallery/#mesh">Objects</a></dt><dd>A mesh with colour and material maps, for Blender, a game or a web page.</dd></div>
<div><dt><a href="${DOCS}/choosing_settings.md">Painted miniatures</a></dt><dd>A mesh too, from a preset for figures on a round base: matt paint and an exact base.</dd></div>
<div><dt><a href="%root%gallery/#splats">Places</a></dt><dd>Gaussian splats to walk through. The version for web pages is 5 to 15 MB.</dd></div>
<div><dt><a href="%root%gallery/#generated">From a few photos</a></dt><dd>A generator draws the sides you didn't photograph, so those are made up. One photo is enough.</dd></div>
</dl>
</section>
<section class="start" id="start">
<h2>Quick start</h2>
<p>You need <a href="https://docs.docker.com/get-docker">Docker</a>, an NVIDIA GPU with 12 GB of memory (6 GB at the least) and the <a href="https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html">NVIDIA Container Toolkit</a>. Film your object all round, 30 to 120 seconds in good light, then:</p>
<div class="code"><pre><code id="commands">git clone ${GITHUB}.git
cd mini-mesh
docker/run.sh /path/to/scan/capture.mp4 sfm --undistort process --mask rembg</code></pre><button type="button" data-copy="#commands">Copy</button></div>
<p>The first run downloads the image (5.1 GB). Training and export took 27 minutes for 84 photos on an RTX 4070. The <a href="${GITHUB}#readme">README</a> has the rest, including the app that shows each step in your browser, and <a href="${DOCS}/choosing_settings.md">Choosing settings</a> says which preset to pick.</p>
</section>
</main>
${footer}`;
  return layout(site, {
    title: "mini-mesh: turn a video into a 3D model",
    about:
      "Open source software that turns a phone video of an object, a miniature or a place into a 3D model, on your own graphics card.",
    path: "",
    image: first.card,
    body,
  });
}

function gallery(site: Site): string {
  const forms = (Object.keys(FORMS) as Form[]).filter((form) => site.models.some((m) => formOf(m) === form));
  const things = site.models.filter((m) => versionsOf(m, site.models)[0] === m).length;
  const cards = site.models
    .map((m) => {
      const poster = m.poster ? `%assets%${m.poster}` : "data:,";
      const strip = m.strip
        ? `<span class="turn" style="background-image: url('%assets%${m.strip}')"></span>`
        : "";
      const form = formOf(m);
      const [first, ...others] = versionsOf(m, site.models);
      // Unfiltered, the first version stands for all of them.
      const standsFor = first === m;
      const also = others.map((o) => FORMS[formOf(o)].name).join(", ");
      return `<li data-form="${form}"${standsFor ? " data-first" : " hidden"}><a href="%root%gallery/${m.slug}/"><span class="picture" style="--stage: ${m.colour}"><img src="${poster}" alt="" loading="lazy" width="1200" height="900">${strip}${label(form)}</span><b>${esc(m.title)}</b><small>${source(m)}</small>${standsFor && also ? `<small class="also">Also: ${also}</small>` : ""}</a></li>`;
    })
    .join("\n");
  const body = `${nav("gallery")}
<main class="gallery">
<h1>Gallery</h1>
<p>Everything here was made with mini-mesh. Open a model to turn it. Some come from phone videos; others test the software on rendered pictures of known 3D models, and say so.</p>
<dl class="forms">
<div><dt>${label("mesh")}</dt><dd>has a surface to print, edit or use in a game.</dd></div>
<div><dt>${label("splats")}</dt><dd>look closest to the photos and keep the surroundings, but have no surface.</dd></div>
${forms.includes("nerf") ? `<div><dt>${label("nerf")}</dt><dd>stores the scene in a neural network, shown here as a film.</dd></div>` : ""}
<div><dt>${label("generated")}</dt><dd>is a mesh a generator made from a few pictures. It guessed the sides nobody filmed.</dd></div>
</dl>
<div class="filter" role="group" aria-label="Show">
<button type="button" value="" aria-pressed="true">All</button>
${forms.map((form) => `<button type="button" value="${form}" aria-pressed="false">${FORMS[form].many}</button>`).join("\n")}
</div>
<ul class="cards">
${cards}
</ul>
</main>
${footer}`;
  return layout(site, {
    title: "Gallery of 3D models made with mini-mesh",
    about: `${things} objects and places as meshes, splats and generated models, to turn in your browser.`,
    path: "gallery/",
    image: site.models[0]?.card,
    body,
  });
}

function modelPage(site: Site, model: Model): string {
  const path = `gallery/${model.slug}/`;
  const { credit } = model;
  const form = formOf(model);
  const versions = versionsOf(model, site.models);
  const rows: [string, string][] = [
    ["Made from", source(model)],
    ["Result", `${label(form)}, ${counted(model)}, ${megabytes(model.size)}`],
  ];
  if (model.where) rows.unshift(["Filmed in", esc(model.where)]);
  if (model.generated)
    rows.push(["Generated by", `${esc(model.generated.by)}. Made up: ${esc(model.generated.invented)}`]);
  if (model.minutes) rows.push(["Training and export", `${model.minutes} minutes on one graphics card`]);
  if (credit)
    rows.push([
      model.source === "renders" ? "Rendered from" : "Based on",
      `<a href="${credit.url}">${esc(credit.title)}</a> by ${esc(credit.by)}, ${esc(credit.licence)}`,
    ]);
  const embed = `<iframe src="${site.origin}${path}?embed" title="${esc(model.title)}, 3D model" width="640" height="480" style="border: 0" loading="lazy" allowfullscreen></iframe>`;
  const pictures = (title: string, files: string[]) =>
    files.length
      ? `<h2>${title}</h2>\n<div class="inputs">\n${files.map((file) => `<img src="%assets%${file}" alt="" loading="lazy">`).join("\n")}\n</div>`
      : "";
  const drawings = model.generated?.drawings;
  const things = site.models.filter((m) => versionsOf(m, site.models)[0] === m);
  const at = things.indexOf(versions[0]);
  const versionLinks =
    versions.length > 1
      ? `<nav class="modes versions" aria-label="Versions of this model">
${versions.map((v) => `<a href="%root%gallery/${v.slug}/"${v === model ? ' aria-current="page"' : ""}>${formIcon(formOf(v))}${FORMS[formOf(v)].name}</a>`).join("\n")}
</nav>`
      : "";
  const beside = (rel: "prev" | "next", other: Model | undefined) =>
    other
      ? `<a rel="${rel}" href="%root%gallery/${other.slug}/">${rel === "prev" ? "←" : ""} ${esc(other.title)} ${rel === "next" ? "→" : ""}</a>`
      : "<span></span>";
  const made = `<a class="made" href="${site.origin}${path}" target="_blank">${esc(model.title)}, made with mini-mesh</a>`;
  const stage =
    form === "nerf"
      ? `<header class="stage alone" data-place style="--stage: ${model.colour}">
<div class="view"><video src="%assets%${model.file}" aria-label="${esc(model.title)}" autoplay muted loop playsinline></video></div>
${nav("model")}
<div class="under">${made}${versionLinks}
<div class="modes"><button type="button" data-play>Pause</button></div></div>
</header>`
      : `<header class="stage alone" style="--stage: ${model.colour}">
${stageParts(model)}
${nav("model")}
<div class="under">${made}${versionLinks}
${modes}</div>
</header>
${stageData([model])}`;
  const FILES = { mesh: "model (GLB)", generated: "model (GLB)", splats: "splat (SOG)", nerf: "film (MP4)" };
  const body = `${stage}
<main class="about">
<nav class="beside" aria-label="Other models">${beside("prev", things[at - 1])}${beside("next", things[at + 1])}</nav>
<h1>${esc(model.title)}</h1>
<p>${esc(model.about)}</p>
<dl class="rows">
${rows.map(([key, value]) => `<div><dt>${key}</dt><dd>${value}</dd></div>`).join("\n")}
</dl>
${model.download ? `<p><a class="button" href="%assets%${model.file}" download="${model.slug}${model.file.slice(model.file.lastIndexOf("."))}">Download the ${FILES[form]}</a></p>` : ""}
${pictures(`${model.inputs.length < model.pictures ? "Some of the" : "The"} ${SOURCES[model.source]}`, model.inputs)}
${drawings ? pictures(`Sides drawn by ${esc(drawings.by)}`, drawings.files) : ""}
${
  model.command
    ? `<h2>How it was made</h2>
${model.besides ? `<p>${esc(model.besides)}</p>\n` : ""}<div class="code"><pre><code id="command">${esc(model.command)}</code></pre><button type="button" data-copy="#command">Copy</button></div>`
    : ""
}
<h2>Put it on your page</h2>
<div class="code"><pre><code id="embed">${esc(embed)}</code></pre><button type="button" data-copy="#embed">Copy</button></div>
</main>
${footer}`;
  return layout(site, {
    title: `${model.title} (${FORMS[form].name}), made with mini-mesh`,
    about: model.about,
    path,
    image: model.card,
    body,
  });
}

/** Every page of the site by its path. */
export function pages(site: Site, steps: Steps | null): Map<string, string> {
  return new Map([
    ["index.html", home(site, steps)],
    ["gallery/index.html", gallery(site)],
    ...site.models.map((m): [string, string] => [`gallery/${m.slug}/index.html`, modelPage(site, m)]),
  ]);
}
