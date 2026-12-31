import "uplot/dist/uPlot.min.css";
import "./style.css";
import { Api, Refused } from "./net/api";
import { ServedFiles } from "./net/files";
import type { DatasetDetail, RunDetail } from "./protocol.gen";
import { Gpu } from "./render/gpu";
import { type Page, Shell } from "./shell";
import { type Item, Scans, versionsOf } from "./state/scans";
import { Work } from "./state/work";
import { dialog } from "./ui/dialog";
import { fill, h } from "./ui/dom";
import type { Chosen } from "./ui/drop";
import { bytes } from "./ui/format";
import { initTheme } from "./ui/theme";
import { checkField, field, initTips, withDefault } from "./ui/tip";
import { LauncherView } from "./views/launcher";
import { comparable, hrefOf, LibraryPage, LibraryPanel, NowRunning } from "./views/library";
import { OnePhotoView, photoHref } from "./views/onephoto";
import { VersusView } from "./views/versus";
import { notice, type ViewContext, type ViewName } from "./views/view";
import { type Actions, type Version, Workspace } from "./workspace";

const POLL_MS = 2000;
const app = document.getElementById("app")!;
const api = new Api();
const files = new ServedFiles();
const gpu = new Gpu(new URLSearchParams(location.search).has("webgl"));

const scans = new Scans(api, files, gpu);

/** What the address asks for: #/ (all scans), #/new, #/new/<run to repeat>, #/compare/<result>/<result>,
 * #/run/<id>/<view> or #/dataset/<id>/<view>/<file to show first>, #/one or #/one/<root>/<name> (a model from one
 * photo); nothing means the scan that runs or ran last. */
interface Route {
  kind: "start" | "home" | "new" | "compare" | "run" | "dataset" | "one";
  id: string;
  view: ViewName | null;
  /** The second result, or the file. */
  other: string;
}

function route(): Route {
  const [kind = "", id = "", view, file = ""] = location.hash
    .replace(/^#\/?/, "")
    .split("/")
    .map(decodeURIComponent);
  if (kind === "new") return { kind, id, view: null, other: "" };
  if (kind === "one") return { kind, id, view: null, other: view ?? "" };
  if (kind === "compare" && id && view) return { kind, id, view: null, other: view };
  if ((kind === "run" || kind === "dataset") && id)
    return { kind, id, view: (view as ViewName | undefined) ?? null, other: file };
  return { kind: location.hash ? "home" : "start", id: "", view: null, other: "" };
}

let shell: Shell;
let panel: LibraryPanel;
let running: NowRunning;
/** Ends what the open page keeps up beside its view. */
let close: () => void = () => {};
let current = "";
let workspace: Workspace | null = null;
/** Where the camera stood in the work that was open last, for another result of the same scan. */
let left: { dataset: string; stood: ViewContext["stood"] } | null = null;
/** What was dropped among the scans, for the new scan that opens next. */
let film: Chosen | null = null;
/** The run that was started last here, with a picture of its video. */
let begun: { run: string; picture: HTMLCanvasElement | null } | null = null;

function begin(): void {
  const { launcher } = api.session;
  panel = new LibraryPanel(scans, launcher);
  running = new NowRunning(scans);
  shell = new Shell({
    panel: panel.el,
    now: running.el,
    size: (names) => panel.size(names),
    commands: () => [
      { label: "All scans", hint: "G", run: () => go("#/") },
      ...(launcher ? [{ label: "New scan", hint: "page", run: () => go("#/new") }] : []),
      ...(launcher ? [{ label: "Model from one photo", hint: "page", run: () => go("#/one") }] : []),
    ],
  });
  fill(app, shell.el);
  addEventListener("keydown", (e) => shell.key(e));
  addEventListener("hashchange", () => void navigate());
  scans.watch(() => workspace?.update());
  void scans.refresh();
  void navigate();
}

/** What a page shows while it has nothing yet, or cannot open. */
function blank(...content: Node[]): Page {
  return {
    name: h("h1", null, "mini-mesh"),
    tools: h("div", { class: "tools" }),
    stage: h("div", { class: "cover" }, content),
    details: h("div"),
    commands: () => [],
    dispose: () => {},
  };
}

async function navigate(): Promise<void> {
  const { kind, id, view, other } = route();
  const key = other || kind === "one" ? `${kind}/${id}/${other}` : `${kind}/${id}`;
  // An address without a file is about the scan that is open, whichever of its files is on show.
  if (key === current || current.startsWith(`${key}/`)) {
    if (view) workspace?.visit(view);
    return;
  }
  leave();
  current = key;
  document.title = "mini-mesh";
  panel.open(null);
  if (kind === "start") {
    if (!scans.captures) await scans.refresh();
    if (current !== key) return;
    const newest = scans.items
      .filter(({ card }) => card)
      .sort((a, b) => (b.card!.created ?? 0) - (a.card!.created ?? 0))[0];
    const first = scans.running ?? newest;
    location.replace(first ? hrefOf(first.capture.dataset, first.card) : "#/");
    return;
  }
  if (kind === "run" || kind === "dataset") return openWork(kind, id, view, key, undefined, other);
  if (kind === "new") {
    const page = new LauncherView(api, scans, id || null, film, (run, picture) => {
      begun = { run, picture };
      go(`#/run/${run}`);
    });
    page.onFocus = () => shell.showDetails();
    film = null;
    return shell.open(page);
  }
  if (kind === "compare") return shell.open(new VersusView(api, files, gpu, scans, id, other));
  if (kind === "one") {
    const project = id && other ? { root: id, name: other } : null;
    return shell.open(new OnePhotoView(api, gpu, project, (root, name) => go(photoHref(root, name))));
  }
  const start = (chosen: Chosen) => {
    film = chosen;
    go("#/new");
  };
  shell.open(new LibraryPage(api, scans, start, () => shell.showDetails()));
}

function leave(): void {
  close();
  close = () => {};
  left = workspace && { dataset: datasetOf(workspace.work), stood: workspace.standing() };
  shell.close();
  workspace = null;
  gpu.onLost = null;
}

const datasetOf = ({ run, dataset }: Work): string => run?.summary.dataset_id ?? dataset?.dataset.id ?? "";

async function openWork(
  kind: "run" | "dataset",
  id: string,
  view: ViewName | null,
  key: string,
  attempt?: number,
  asked = "",
) {
  const before = left;
  shell.open(blank(notice("busy", "Opening")));
  let detail: RunDetail | DatasetDetail;
  try {
    detail = kind === "run" ? await api.run(id, attempt) : await api.dataset(id);
  } catch (error) {
    if (current === key)
      shell.open(
        blank(
          notice(
            "failed",
            "The scan did not open",
            h("p", null, (error as Error).message),
            h("a", { href: "#/" }, "All scans"),
          ),
        ),
      );
    return;
  }
  if (current !== key) return;
  const work = Work.of(detail);
  // A run that has just begun is not in the list yet.
  if (work.open && scans.running?.card?.run !== id) void scans.refresh();
  let stopEvents = () => {};
  let poll = 0;
  let closed = false;

  const fetchDataset = async () => {
    const dataset = await api.dataset(work.run?.summary.dataset_id ?? id);
    if (closed) return;
    work.setDataset(dataset);
    if (dataset.prep === "building") poll = window.setTimeout(refreshDataset, POLL_MS);
    workspace?.update();
  };
  const refreshDataset = () => fetchDataset().catch((error: Error) => tell(error));
  const skips = () => work.run?.state.stages.filter((s) => s.state === "skipped").length ?? 0;
  let seenSkips = 0;
  const inherit = () => {
    if (skips() === seenSkips) return;
    seenSkips = skips();
    void refreshDataset();
  };

  const follow = () => {
    stopEvents();
    if (!work.open || !work.run) return;
    const { state } = work.run;
    stopEvents = api.events(id, state.attempt, () => state.seq, {
      connected: (connection) => workspace?.setConnection(connection),
      message: (event) => {
        const outcome = work.apply(event);
        if (outcome === "gap" || (outcome === "applied" && event.type === "attempt")) void refreshRun();
        if (outcome === "applied") {
          inherit();
          workspace?.update();
        }
      },
    });
  };
  const refreshRun = async () => {
    try {
      const fresh = await api.run(id, work.run?.state.attempt);
      if (closed) return;
      work.setRun(fresh);
      follow();
      inherit();
      workspace?.update();
    } catch (error) {
      tell(error as Error);
    }
  };

  const reopen = (next?: number) => {
    leave();
    void openWork(kind, id, null, key, next);
  };
  if (kind === "run" && skips()) {
    seenSkips = skips();
    await fetchDataset().catch(() => {}); // the run's own artifacts still show
    if (current !== key) return;
  }
  const shown = new Workspace({
    work,
    stood: before?.dataset === datasetOf(work) ? before.stood : null,
    files,
    gpu,
    api,
    view,
    asked: asked || null,
    still: () => import("./render/still"),
    first: begun?.run === id ? begun.picture : null,
    pickAttempt: reopen,
    opened: (name) =>
      history.replaceState(null, "", `#/${kind}/${encodeURIComponent(id)}${name ? `/${name}` : ""}`),
    around: running.el,
    shell,
    buildPrep: () => {
      if (work.prep?.state !== "missing") return;
      work.prep.state = "building";
      api.buildPrep(work.prep.id).then(refreshDataset, (error: Error) => {
        work.prep = { id: work.prep!.id, state: "failed", problem: error.message };
        shown.update();
      });
    },
    actions: (w) => actions(w, reopen),
  });
  workspace = shown;
  document.title = `${work.title} · mini-mesh`;
  shell.open(shown);
  panel.open(`#/${kind}/${encodeURIComponent(id)}${asked ? `/result/${encodeURIComponent(asked)}` : ""}`);
  close = () => {
    closed = true;
    clearTimeout(poll);
    stopEvents();
  };
  if (work.dataset?.prep === "building") poll = window.setTimeout(refreshDataset, POLL_MS);
  follow();
}

// ---- actions on a run ----

let stopping = "";

function actions(work: Work, reopen: (attempt?: number) => void): Actions {
  const { run } = work;
  const may = run !== null && api.session.launcher && !run.summary.imported;
  return {
    stop: may && work.open ? () => confirmStop(work, run.state.attempt) : undefined,
    stopping: stopping === work.id,
    resume: may && !work.open && run.summary.resumable ? () => askResume(work, reopen) : undefined,
    share: () => askExport(work),
    again:
      run && !work.open && api.session.launcher
        ? () => go(`#/new/${encodeURIComponent(run.summary.id)}`)
        : undefined,
    others: () => others(work),
    versions: () => versions(work),
  };
}

/** The result that WORK shows, as the list of scans has it. */
function itemOf(work: Work): Item | undefined {
  const { id, other } = route();
  const asked = scans.items.find(({ card }) => card?.dataset === id && card.artifact === other);
  return (
    scans.items.find(({ card }) => card?.run === work.id) ??
    asked ??
    scans.items.find(({ card }) => card?.dataset === work.id && card.artifact)
  );
}

/** The forms that the capture of WORK was made into, with the way to the best result of each. */
function versions(work: Work): Version[] {
  const own = itemOf(work);
  if (!own) return [];
  const same = scans.items.filter(({ capture }) => capture === own.capture);
  return versionsOf(same, own).map(({ form, item }) => ({
    form,
    // A run opens at its last step, which may be the comparison.
    href: hrefOf(item.capture.dataset, item.card) + (item.card?.run ? "/result" : ""),
    open: item === own,
  }));
}

/** The other results that can stand beside the one of WORK, those of the same capture first. */
function others(work: Work): { name: string; href: string }[] {
  const own = itemOf(work);
  if (!comparable(own?.card ?? null)) return [];
  const done = scans.items.filter(({ card }) => comparable(card));
  const far = ({ capture }: Item) => Number(capture !== own!.capture);
  return done
    .filter((item) => item !== own)
    .sort((a, b) => far(a) - far(b))
    .map(({ capture, card }) => ({
      name: card!.name === capture.name ? card!.name : `${capture.name}, ${card!.name}`,
      href: `#/compare/${encodeURIComponent(own!.card!.result)}/${encodeURIComponent(card!.result)}`,
    }));
}

function confirmStop(work: Work, attempt: number): void {
  const problem = h("p", { class: "problem", role: "alert" });
  const go = h("button", { type: "button", class: "danger", onclick: () => stop() }, "Stop the run");
  const stop = async () => {
    problem.textContent = "";
    go.disabled = true;
    stopping = work.id;
    workspace?.update();
    try {
      await api.stop(work.id, attempt);
      box.close();
    } catch (error) {
      if (box.open) problem.textContent = (error as Error).message;
      else tell(error as Error);
      go.disabled = false;
    }
    stopping = "";
    workspace?.update();
  };
  const box = dialog(
    "Stop this run?",
    h(
      "p",
      null,
      "Finished steps keep their results. Training can resume from its last checkpoint; without one it has to run again.",
    ),
    problem,
    h("div", { class: "buttons" }, go, h("button", { type: "button", onclick: () => box.close() }, "Cancel")),
  );
}

function askResume(work: Work, reopen: (attempt?: number) => void): void {
  const step = h("input", {
    type: "number",
    id: "resume-step",
    min: "0",
    step: "1",
    placeholder: "last checkpoint",
  });
  const problem = h("p", { class: "problem", role: "alert" });
  const go = async (e: Event) => {
    e.preventDefault();
    try {
      const { attempt } = await api.resume(work.id, { step: step.value ? Number(step.value) : null });
      box.close();
      reopen(attempt);
    } catch (error) {
      problem.textContent = (error as Error).message;
    }
  };
  const box = dialog(
    "Resume training",
    h(
      "form",
      { onsubmit: go },
      field(
        "Checkpoint step",
        withDefault(
          "The checkpoint to resume from. Steps after it are trained again, as a new attempt of this run.",
          "last checkpoint",
        ),
        step,
      ),
      problem,
      h("div", { class: "buttons" }, h("button", { type: "submit", class: "primary" }, "Resume")),
    ),
  );
}

function askExport(work: Work): void {
  const scored = work.having("scores").length > 0;
  const comparison = work.dataset?.dataset.kind === "benchmark";
  const truth = h("input", { type: "checkbox", required: comparison });
  const preview = h("input", { type: "checkbox" });
  const snapshots = h("input", { type: "checkbox" });
  const more =
    work.having("mesh_snapshot", "splat_snapshot").length > 0 || work.having("eval_image").length > 1;
  const out = h("div", { role: "status" });
  const go = h("button", { type: "submit", class: "primary" }, "Make the file");
  const submit = async (e: Event) => {
    e.preventDefault();
    go.disabled = true;
    fill(out, h("p", { class: "hint" }, "Collecting the files…"));
    try {
      const done = await api.exportPage({
        source: work.id,
        attempt: work.run?.state.attempt ?? null,
        mode: preview.checked ? "preview" : "fidelity",
        with_gt: truth.checked,
        with_snapshots: snapshots.checked,
        max_mb: null,
      });
      const name = done.artifact.resources[0].name;
      fill(
        out,
        h(
          "a",
          { class: "button primary", href: files.url(done.artifact, name), download: name },
          `Download ${name} (${bytes(done.bytes)})`,
        ),
        h(
          "table",
          { class: "facts-table" },
          done.sections.map((s) =>
            h("tr", null, h("th", { scope: "row" }, s.name), h("td", null, bytes(s.bytes))),
          ),
        ),
      );
    } catch (error) {
      fill(out, h("p", { class: "problem" }, (error as Error).message));
    }
    go.disabled = false;
  };
  dialog(
    "Share as a web page",
    h(
      "form",
      { onsubmit: submit },
      h("p", null, "One HTML file that opens offline."),
      scored &&
        checkField(
          "Include the exact meshes, if you may share them",
          withDefault(
            `Adds the meshes that the scores were measured against${comparison ? "; a comparison needs them" : ""}. Their licence may not allow sharing.`,
            "off",
          ),
          truth,
        ),
      more &&
        checkField(
          "Include the training",
          withDefault(
            "Adds all snapshots and test photos from during the training, which makes the file larger. Without it only the last ones are included.",
            "off",
          ),
          snapshots,
        ),
      api.session.preview_export &&
        checkField(
          "Smaller file",
          withDefault(
            "Compresses meshes and splats again, with some loss. A comparison then cannot show distances to the exact mesh.",
            "off",
          ),
          preview,
        ),
      h("div", { class: "buttons" }, go),
      out,
    ),
  );
}

function tell(error: Error): void {
  dialog("Error", h("p", { role: "alert" }, error.message));
}

// ---- start ----

function go(hash: string): void {
  location.hash = hash;
}

initTheme();
initTips();
api.open().then(begin, (error: Error) => {
  const refused = error instanceof Refused && (error.status === 401 || error.status === 403);
  const help = "Open the address that the app printed when it started. It contains the key for this session.";
  fill(
    app,
    notice(
      "failed",
      refused ? "This page is not signed in" : "The app did not start",
      h("p", null, refused ? help : error.message),
    ),
  );
});
