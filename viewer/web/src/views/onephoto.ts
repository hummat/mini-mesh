// One photo of a miniature to a model: the steps of `scripts/create.py`, with the price on every
// button that spends it. Nothing is ordered without a click on such a button.

import type { Api } from "../net/api";
import type { PhotoIndex, PhotoModel, PhotoProject, PhotoView } from "../protocol.gen";
import type { Gpu } from "../render/gpu";
import type { Page } from "../shell";
import { type Child, fill, h, redraw } from "../ui/dom";
import type { Command } from "../ui/palette";
import { section } from "../ui/section";
import { drawnSide, maskedPhoto } from "./enlarge";
import { ModelView } from "./photomodel";
import { notice } from "./view";

const POLL_MS = 1500;
const STEPS: Record<string, string> = {
  mask: "Masking the figure",
  draw: "Drawing the sides",
  accept: "Taking the drawing",
  redo: "Dropping the drawing",
  skip: "Putting the drawing aside",
  order: "Making the model",
};
const CAPTIONS: Record<PhotoView["state"], string> = {
  accepted: "accepted",
  proposed: "look at it",
  requested: "to draw",
  skipped: "left out",
};
const SHOWS = [
  ["front", "the figure's front"],
  ["mount-left", "a rider and mount, the mount's left side"],
  ["mount-right", "a rider and mount, the mount's right side"],
] as const;

export const dollars = (usd: number): string => `$${usd.toFixed(2)}`;

export class OnePhotoView implements Page {
  readonly name = h("div", { class: "name" }, h("h1", null, "One photo"));
  readonly tools = h("div", { class: "tools" });
  readonly details = h("div");
  readonly stage = h("div", { class: "fresh one" }, notice("busy", "Opening"));
  private readonly api: Api;
  private readonly gpu: Gpu;
  private readonly project: { root: string; name: string } | null;
  private readonly opened: (root: string, name: string) => void;
  private readonly head = h("div");
  private readonly steps = h("div");
  private readonly busy = h("div");
  private readonly said = h("pre", { class: "command" });
  private readonly problem = h("p", { class: "problem", role: "alert" });
  // What is typed outlives the redraws of the steps: an order takes the diameter shown here.
  private readonly base = h("input", {
    type: "number",
    min: "1",
    max: "1000",
    step: "0.5",
    placeholder: "no round base",
  });
  private readonly notes = new Map<string, HTMLInputElement>();
  private readonly sharper = h("input", { type: "checkbox", onchange: () => this.draw() });
  private lost = false;
  private index: PhotoIndex | null = null;
  private state: PhotoProject | null = null;
  private timer = 0;
  private closed = false;
  private sending = false;
  private shown: { file: string; model: ModelView } | null = null;

  constructor(
    api: Api,
    gpu: Gpu,
    project: { root: string; name: string } | null,
    opened: (root: string, name: string) => void,
  ) {
    this.api = api;
    this.gpu = gpu;
    this.project = project;
    this.opened = opened;
    void this.load();
  }

  commands(): Command[] {
    return this.shown?.model.view.commands() ?? [];
  }

  key(event: KeyboardEvent): boolean {
    return this.shown?.model.view.key(event) ?? false;
  }

  dispose(): void {
    this.closed = true;
    clearTimeout(this.timer);
    this.shown?.model.dispose();
  }

  private async load(): Promise<void> {
    let failed = false;
    try {
      this.index ??= await this.api.photos();
      if (this.project) this.state = await this.api.photo(this.project.root, this.project.name);
    } catch (error) {
      if (this.closed) return;
      failed = true;
      const { message } = error as Error;
      // A page that is open stays, with what was typed on it.
      if (this.stage.contains(this.head)) {
        this.lost = true;
        fill(this.problem, `${message} Trying again.`);
      } else fill(this.stage, notice("failed", "This did not open", h("p", null, message)));
    }
    if (this.closed) return;
    if (!failed) {
      if (this.lost) fill(this.problem);
      this.lost = false;
      this.draw();
    }
    clearTimeout(this.timer); // send() may load while a poll is under way
    if (failed || this.state?.job?.running) this.timer = window.setTimeout(() => void this.load(), POLL_MS);
  }

  /** Send a command and follow the job it starts. */
  private async send(command: () => Promise<unknown>): Promise<void> {
    if (this.sending) return; // a second click orders nothing twice
    this.sending = true;
    fill(this.problem);
    try {
      await command();
    } catch (error) {
      fill(this.problem, (error as Error).message);
    }
    this.sending = false;
    clearTimeout(this.timer);
    await this.load();
  }

  private draw(): void {
    const prices = this.index!.prices;
    if (!this.stage.contains(this.head)) fill(this.stage, this.head, this.problem, this.busy, this.steps);
    redraw(this.head, `${prices.key_set}`, () => [
      h(
        "p",
        null,
        `A photo of a painted miniature becomes a model: the figure is masked on this computer, an image model draws the other sides, you look at them, and Tripo makes the model. Drawing three sides and making the model cost about ${dollars(3 * prices.drawing.usd + prices.model.usd)} together, with your own key.`,
      ),
      !prices.key_set &&
        h(
          "div",
          { class: "banner", role: "alert" },
          h(
            "p",
            null,
            `${prices.key} is not set, so nothing can be drawn or ordered. Masking works without it. Get a key at `,
            h("a", { href: prices.key_page, target: "_blank", rel: "noreferrer" }, prices.key_page),
            `, set ${prices.key} in the environment and start the app again.`,
          ),
        ),
    ]);
    if (!this.project) {
      redraw(this.steps, "start", () => this.start());
      return;
    }
    const state = this.state!;
    const job = state.job;
    redraw(this.busy, `${job?.running}${job?.error}${job?.step}`, () => {
      if (job?.running) return [notice("busy", STEPS[job.step] ?? job.step), this.said];
      if (job?.error)
        return [
          notice("failed", `${STEPS[job.step] ?? job.step} did not finish`, h("p", null, job.error)),
          this.said,
        ];
      return [];
    });
    this.said.textContent = job?.log.trimEnd() ?? "";
    this.said.scrollTop = this.said.scrollHeight;
    const shown = { ...state, job: job ? { running: job.running } : null };
    const key = JSON.stringify(shown) + prices.key_set + this.sharper.checked;
    redraw(this.steps, key, () => this.stepsOf(state));
  }

  private start(): Child[] {
    const { projects } = this.index!;
    const roots = this.api.session.roots;
    const file = h("input", { type: "file", accept: ".png,.jpg,.jpeg,.webp", "aria-label": "Photo" });
    const shows = h(
      "select",
      null,
      SHOWS.map(([value, label]) => h("option", { value }, label)),
    );
    const about = h("input", {
      type: "text",
      maxLength: 300,
      placeholder: "a mounted warrior with a sword in his right hand",
    });
    const root = h(
      "select",
      null,
      roots.map((r) => h("option", { value: r.label }, `${r.label} (${r.name})`)),
    );
    const go = h("button", { type: "submit", class: "primary" }, "Mask the figure (free)");
    const submit = (event: Event) => {
      event.preventDefault();
      const photo = file.files?.[0];
      if (!photo) {
        fill(this.problem, "Choose a photo first.");
        return;
      }
      void this.send(async () => {
        const made = await this.api.startPhoto(root.value, photo, shows.value, about.value);
        this.opened(made.root, made.name);
      });
    };
    return [
      h(
        "form",
        { class: "step", onsubmit: submit },
        h("h2", null, "Start with a photo"),
        h("label", { class: "field" }, h("span", null, "Photo"), file),
        h("label", { class: "field" }, h("span", null, "It shows"), shows),
        h("label", { class: "field" }, h("span", null, "About the figure"), about),
        roots.length > 1 && h("label", { class: "field" }, h("span", null, "Folder"), root),
        h(
          "p",
          { class: "hint" },
          "Say which hand holds what, so that the drawings do not mirror the figure.",
        ),
        go,
      ),
      projects.length > 0 &&
        h(
          "section",
          { class: "step" },
          h("h2", null, "Carry on"),
          h(
            "ul",
            null,
            projects.map((p) => h("li", null, h("a", { href: photoHref(p.root, p.name) }, p.name))),
          ),
        ),
    ];
  }

  private stepsOf(state: PhotoProject): Child[] {
    const { prices } = this.index!;
    const idle = !state.job?.running;
    const { root, name } = state;
    const url = (path: string) =>
      `/api/photo/${encodeURIComponent(root)}/${encodeURIComponent(name)}/files/${path}`;
    const given = state.views.filter((v) => v.origin !== "generated");
    const drawn = state.views.filter((v) => v.origin === "generated");
    const front = state.redraw;
    const decided =
      state.views.length > 0 &&
      [...state.views, ...(front ? [front] : [])].every(
        (v) => v.state === "accepted" || v.state === "skipped",
      ) &&
      state.to_draw === 0;
    if (given.length === 0) return [];
    const photos = () =>
      given.map((v) =>
        h(
          "figure",
          null,
          v.masked ? maskedPhoto(url(v.masked), `your photo, the ${v.side}, masked`) : null,
          h("figcaption", null, `your photo: ${v.side}`),
        ),
      );
    const sections: Child[] = [
      h(
        "section",
        { class: "step" },
        h("h2", null, "1. Mask"),
        h("div", { class: "pictures" }, photos()),
        h(
          "p",
          { class: "hint" },
          "A part that is missing here is missing in the model, and a piece of table that is still there becomes part of it. Then start again with another photo. Click a picture to enlarge it.",
        ),
      ),
    ];
    const sharpen = state.can_redraw && this.sharper.checked;
    const count = state.to_draw + (sharpen ? 1 : 0);
    const drawCost = count * prices.drawing.usd;
    const what = sharpen || front?.state === "requested" ? "picture" : "side";
    sections.push(
      h(
        "section",
        { class: "step" },
        h("h2", null, "2. The other sides"),
        // The photo beside the drawings, to compare hands and weapons with
        drawn.length > 0 &&
          h(
            "div",
            { class: "pictures" },
            photos(),
            drawn.map((v) => this.drawing(v, url, idle)),
          ),
        front && this.redrawn(front, given, url, idle),
        (state.to_draw > 0 || state.can_redraw) &&
          h(
            "div",
            { class: "order" },
            state.can_redraw &&
              h(
                "label",
                {
                  class: "check",
                  title:
                    "Helps when the figure is small or blurred in the photo. Check the face of the redraw, above all the mouth.",
                },
                this.sharper,
                `Redraw the photo sharper too (${dollars(prices.drawing.usd)} more)`,
              ),
            h(
              "button",
              {
                type: "button",
                class: "primary",
                disabled: !idle || !prices.key_set || count === 0,
                onclick: () =>
                  void this.send(() => this.api.drawPhoto(root, name, Number(drawCost.toFixed(2)), sharpen)),
              },
              `Draw ${count} ${what}${count === 1 ? "" : "s"} for ${dollars(drawCost)}`,
            ),
            h(
              "p",
              { class: "hint" },
              `${prices.drawing.title}, about ${dollars(prices.drawing.usd)} a drawing. ${prices.drawing.notice}.`,
            ),
          ),
      ),
    );
    const { base } = this;
    sections.push(
      h(
        "section",
        { class: "step" },
        h("h2", null, "3. The model"),
        h("label", { class: "field" }, h("span", null, "Base diameter (mm)"), base),
        h(
          "p",
          { class: "hint" },
          "The width of the round base at the bottom, such as 25 or 40: it gives the model its real size and an exact base. Leave it empty for a figure without one.",
        ),
        h(
          "div",
          { class: "order" },
          h(
            "button",
            {
              type: "button",
              class: "primary",
              disabled: !idle || !prices.key_set || !decided,
              onclick: () =>
                void this.send(() =>
                  this.api.orderPhoto(root, name, prices.model.usd, base.value ? Number(base.value) : null),
                ),
            },
            `${state.models.length ? "Order another model" : "Order the model"} for ${dollars(prices.model.usd)}`,
          ),
          h(
            "p",
            { class: "hint" },
            decided
              ? `${prices.model.title}. ${prices.model.notice}.`
              : "Look at every side first, and accept it or leave it out.",
          ),
          state.models.length > 0 &&
            h("p", { class: "hint" }, "The model below is paid for and stays. Another one costs again."),
        ),
      ),
    );
    const newest = state.models.at(-1);
    if (newest) sections.push(this.result(newest, state.models.slice(0, -1).toReversed(), url));
    return sections;
  }

  /** The newest model in the 3D view with its picture sheet, and the files of the models before it. */
  private result(newest: PhotoModel, older: PhotoModel[], url: (path: string) => string): Child {
    const { root, name } = this.project!;
    if (this.shown?.file !== newest.view) {
      this.shown?.model.dispose();
      const id = `photo-${root}-${name}-${newest.view}`;
      this.shown = { file: newest.view, model: new ModelView(this.api, this.gpu, id, url(""), newest) };
      fill(this.details, section("light", "Light", this.shown.model.light, true).el);
    }
    const files = (m: PhotoModel) =>
      h(
        "p",
        null,
        h("a", { href: url(m.file), download: "" }, "Download the model"),
        m.web ? [" or ", h("a", { href: url(m.web), download: "" }, "a small copy for web pages")] : null,
      );
    return h(
      "section",
      { class: "step" },
      h("h2", null, "4. Result"),
      this.shown.model.el,
      h("p", { class: "hint" }, "Drag to turn, wheel to zoom. The light is in the panel on the right."),
      newest.sheet
        ? h(
            "a",
            { href: url(newest.sheet), target: "_blank" },
            h("img", { src: url(newest.sheet), alt: "The model beside its pictures", class: "sheet" }),
          )
        : h("p", null, "No picture sheet."),
      files(newest),
      older.length > 0 && h("div", null, h("h3", null, "Models ordered before"), older.map(files)),
      h(
        "p",
        { class: "hint" },
        "Generated by an AI model from pictures: parts no picture shows are invented. Don't measure on it.",
      ),
    );
  }

  /** The redrawn front beside the photo it would replace. */
  private redrawn(view: PhotoView, given: PhotoView[], url: (path: string) => string, idle: boolean): Child {
    const photo = given.find((v) => v.side === "front")!;
    return h(
      "div",
      { class: "compare" },
      h(
        "figure",
        null,
        photo.masked ? maskedPhoto(url(photo.masked), "your photo of the front, to compare") : null,
        h("figcaption", null, "your photo"),
      ),
      this.drawing(view, url, idle),
    );
  }

  private drawing(view: PhotoView, url: (path: string) => string, idle: boolean): Child {
    const { root, name } = this.project!;
    const redrawn = view.origin === "redrawn";
    const side = redrawn ? "redrawn front" : view.side;
    const keep = redrawn ? "Keep my photo" : "Leave out";
    const note =
      this.notes.get(view.side) ??
      h("input", {
        type: "text",
        maxLength: 500,
        placeholder: "what is wrong with it",
        "aria-label": `What is wrong with the ${side}`,
      });
    this.notes.set(view.side, note);
    const review = (decision: "accept" | "redo" | "skip") => () =>
      void this.send(async () => {
        await this.api.reviewPhoto(root, name, view.side, decision, note.value || null);
        note.value = ""; // it was about this drawing
      });
    return h(
      "figure",
      null,
      view.picture && (view.state === "accepted" || view.state === "proposed")
        ? drawnSide(url(view.picture), redrawn ? "the redrawn front" : `the ${view.side}, drawn`)
        : h(
            "div",
            { class: "side empty" },
            view.state !== "skipped" ? "not drawn yet" : redrawn ? "you keep your photo" : "left out",
          ),
      h(
        "figcaption",
        null,
        `${side}: ${redrawn && view.state === "skipped" ? "not used" : CAPTIONS[view.state]}`,
      ),
      view.looks_like_front && h("p", { class: "problem" }, "This looks like the front again."),
      view.state === "proposed" &&
        h(
          "button",
          { type: "button", class: "button", disabled: !idle, onclick: review("accept") },
          "Accept",
        ),
      view.state !== "requested" && [
        view.state !== "skipped" && note,
        h(
          "button",
          { type: "button", class: "button", disabled: !idle, onclick: review("redo") },
          "Draw again",
        ),
      ],
      // A photo to be redrawn can be kept before anything is drawn.
      view.state !== "skipped" &&
        (redrawn || view.state !== "requested") &&
        h("button", { type: "button", class: "button", disabled: !idle, onclick: review("skip") }, keep),
    );
  }
}

export const photoHref = (root: string, name: string): string =>
  `#/one/${encodeURIComponent(root)}/${encodeURIComponent(name)}`;
