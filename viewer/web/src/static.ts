import "uplot/dist/uPlot.min.css";
import "./style.css";
import { EmbeddedFiles } from "./net/files";
import type { StaticManifest } from "./protocol.gen";
import { Gpu } from "./render/gpu";
import { Shell } from "./shell";
import { Work } from "./state/work";
import { fill, h } from "./ui/dom";
import { initTheme } from "./ui/theme";
import { initTips } from "./ui/tip";
import { notice } from "./views/view";
import { Workspace } from "./workspace";

/** The page of a one-file export: the same views on data embedded in the page. */
function start(): void {
  initTheme();
  initTips();
  const app = document.getElementById("app")!;
  const text = document.getElementById("mm-manifest")?.textContent;
  if (!text)
    return fill(
      app,
      notice("failed", "This page holds no data", h("p", null, "Make an export from the viewer.")),
    );
  const manifest = JSON.parse(text) as StaticManifest;
  const work = Work.of(manifest.detail, manifest.dataset_artifacts);
  document.title = `${work.title} · mini-mesh`;
  const shell = new Shell(null);
  fill(app, shell.el);
  shell.open(
    new Workspace({
      work,
      files: new EmbeddedFiles(),
      gpu: new Gpu(new URLSearchParams(location.search).has("webgl")),
      api: null,
      view: null,
      remark: manifest.mode === "preview" ? "Preview quality" : undefined,
      shell,
    }),
  );
  addEventListener("keydown", (e) => shell.key(e));
}

addEventListener("DOMContentLoaded", start);
