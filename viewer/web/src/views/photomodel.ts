// The model of a one-photo project in the app's 3D view: the result view on one file.

import type { Api } from "../net/api";
import { ServedFiles } from "../net/files";
import type { Artifact, PhotoModel } from "../protocol.gen";
import type { Gpu } from "../render/gpu";
import { Photos } from "../state/photos";
import { Work } from "../state/work";
import { h } from "../ui/dom";
import { onThemeChange } from "../ui/theme";
import { ResultView } from "./result";
import type { ViewContext } from "./view";

class ProjectFiles extends ServedFiles {
  private readonly base: string;

  constructor(base: string) {
    super();
    this.base = base;
  }

  override url(_artifact: Artifact, name: string): string {
    return `${this.base}${name}`;
  }
}

export class ModelView {
  readonly el: HTMLElement;
  readonly view: ResultView;
  private readonly stopTheme: () => void;

  /** FILES is the address of the project's files, with its trailing slash. */
  constructor(api: Api, gpu: Gpu, id: string, files: string, model: PhotoModel) {
    const artifact: Artifact = {
      id,
      rev: 1,
      role: "mesh",
      attempt: null,
      frame: null,
      status: "ok",
      problem: null,
      resources: [{ name: model.view, size: model.size, identity: "", relpath: null, stat: null }],
      edges: [],
      meta: { label: "Model from one photo" },
    };
    const work = Work.of({
      kind: "dataset",
      dataset: { id, title: id, kind: "dataset", root: "", path: "", modified: 0 },
      artifacts: [artifact],
      experiments: [],
      prep: "unavailable",
      prep_problem: null,
    });
    const served = new ProjectFiles(files);
    const none = () => {};
    const context: ViewContext = {
      work,
      asked: null,
      files: served,
      photos: new Photos(work, served, none),
      gpu,
      selection: { frame: null },
      api,
      open: none,
      pick: none,
      reveal: none,
      changed: none,
      ready: none,
      stood: null,
    };
    this.view = new ResultView(context);
    this.el = h(
      "div",
      null,
      h("div", { class: "tools" }, this.view.tools),
      h("div", { class: "model" }, this.view.scene, this.view.over),
    );
    this.stopTheme = onThemeChange(() => this.view.recolour());
  }

  /** The light controls, for the panel beside the page. */
  get light(): HTMLElement {
    return this.view.sections!.light!;
  }

  dispose(): void {
    this.stopTheme();
    this.view.dispose();
  }
}
