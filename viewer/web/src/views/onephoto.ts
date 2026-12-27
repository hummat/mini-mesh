// One photo of a miniature to a model: the steps of `scripts/create.py`, with the price on every
// button that spends it. Nothing is ordered without a click on such a button.

import type { Api } from "../net/api";
import type { PhotoIndex, PhotoProject, PhotoView } from "../protocol.gen";
import type { Page } from "../shell";
import { type Child, fill, h, redraw } from "../ui/dom";
import type { Command } from "../ui/palette";
import { notice } from "./view";

const POLL_MS = 1500;
const STEPS: Record<string, string> = {
  mask: "Cutting out the figure",
  draw: "Drawing the sides",
  accept: "Taking the drawing",
  redo: "Dropping the drawing",
  order: "Making the model",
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
  private readonly project: { root: string; name: string } | null;
  private readonly opened: (root: string, name: string) => void;
  private readonly head = h("div");
  private readonly steps = h("div");
  private readonly busy = h("div");
  private readonly said = h("pre", { class: "command" });
  private readonly problem = h("p", { class: "problem", role: "alert" });
  private index: PhotoIndex | null = null;
  private state: PhotoProject | null = null;
  private timer = 0;
  private closed = false;
  private sending = false;

  constructor(
    api: Api,
    project: { root: string; name: string } | null,
    opened: (root: string, name: string) => void,
  ) {
    this.api = api;
    this.project = project;
    this.opened = opened;
    void this.load();
  }

  commands(): Command[] {
    return [];
  }

  dispose(): void {
    this.closed = true;
    clearTimeout(this.timer);
  }

  private async load(): Promise<void> {
    try {
      this.index ??= await this.api.photos();
      if (this.project) this.state = await this.api.photo(this.project.root, this.project.name);
    } catch (error) {
      if (this.closed) return;
      fill(this.stage, notice("failed", "This did not open", h("p", null, (error as Error).message)));
      return;
    }
    if (this.closed) return;
    this.draw();
    if (this.state?.job?.running) this.timer = window.setTimeout(() => void this.load(), POLL_MS);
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
        "A photo of a painted miniature becomes a model: it is cut out on this computer, an image model draws the other sides, you look at them, and Tripo makes the model. Drawing and making the model cost money, with your own key.",
      ),
      !prices.key_set &&
        h(
          "div",
          { class: "banner", role: "alert" },
          h(
            "p",
            null,
            `${prices.key} is not set, so nothing can be drawn or ordered. Cutting out works without it. Get a key at `,
          ),
          h("a", { href: prices.key_page, target: "_blank", rel: "noreferrer" }, prices.key_page),
          h("p", null, `Set ${prices.key} in the environment and start the app again.`),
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
    redraw(this.steps, JSON.stringify(shown) + prices.key_set, () => this.stepsOf(state));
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
    const go = h("button", { type: "submit", class: "primary" }, "Cut it out (free)");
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
    const given = state.views.filter((v) => v.origin === "given");
    const drawn = state.views.filter((v) => v.origin === "generated");
    const accepted =
      state.views.length > 0 && state.views.every((v) => v.state === "accepted") && state.to_draw === 0;
    const picture = (path: string, alt: string) => h("img", { src: url(path), alt, class: "cut" });
    const sections: Child[] = [
      h(
        "section",
        { class: "step" },
        h("h2", null, "1. Cut out"),
        h(
          "div",
          { class: "pictures" },
          given.map((v) =>
            h(
              "figure",
              null,
              v.masked ? picture(v.masked, `${v.side}, cut out`) : null,
              h("figcaption", null, `your photo: ${v.side}`),
            ),
          ),
        ),
        h(
          "p",
          { class: "hint" },
          "A part that is missing here is missing in the model, and a piece of table that is still there becomes part of it. Then start again with another photo.",
        ),
      ),
    ];
    if (given.length === 0) return sections.slice(0, 0);
    const drawCost = state.to_draw * prices.drawing.usd;
    sections.push(
      h(
        "section",
        { class: "step" },
        h("h2", null, "2. The other sides"),
        h(
          "div",
          { class: "pictures" },
          drawn.map((v) => this.drawing(v, url, idle)),
        ),
        state.to_draw > 0 &&
          h(
            "div",
            { class: "order" },
            h(
              "button",
              {
                type: "button",
                class: "primary",
                disabled: !idle || !prices.key_set,
                onclick: () =>
                  void this.send(() => this.api.drawPhoto(root, name, Number(drawCost.toFixed(2)))),
              },
              `Draw ${state.to_draw} side${state.to_draw > 1 ? "s" : ""} for ${dollars(drawCost)}`,
            ),
            h(
              "p",
              { class: "hint" },
              `${prices.drawing.title}, about ${dollars(prices.drawing.usd)} a drawing. ${prices.drawing.notice}.`,
            ),
          ),
      ),
    );
    const base = h("input", {
      type: "number",
      min: "1",
      max: "1000",
      step: "0.5",
      placeholder: "no round base",
    });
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
              disabled: !idle || !prices.key_set || !accepted,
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
            accepted
              ? `${prices.model.title}. ${prices.model.notice}.`
              : "Look at every side and accept it first.",
          ),
          state.models.length > 0 &&
            h("p", { class: "hint" }, "The model below is paid for and stays. Another one costs again."),
        ),
      ),
    );
    if (state.models.length > 0)
      sections.push(
        h(
          "section",
          { class: "step" },
          h("h2", null, "4. Result"),
          state.models
            .toReversed()
            .map((m) =>
              h(
                "div",
                null,
                m.sheet
                  ? h(
                      "a",
                      { href: url(m.sheet), target: "_blank" },
                      h("img", { src: url(m.sheet), alt: "The model beside its pictures", class: "sheet" }),
                    )
                  : h("p", null, "No picture sheet."),
                h(
                  "p",
                  null,
                  h("a", { href: url(m.file), download: "" }, "Download the model"),
                  m.web
                    ? [" or ", h("a", { href: url(m.web), download: "" }, "a small copy for web pages")]
                    : null,
                ),
              ),
            ),
          h(
            "p",
            { class: "hint" },
            "Generated by an AI model from pictures: parts no picture shows are invented. Don't measure on it.",
          ),
        ),
      );
    return sections;
  }

  private drawing(view: PhotoView, url: (path: string) => string, idle: boolean): Child {
    const { root, name } = this.project!;
    const note = h("input", {
      type: "text",
      maxLength: 500,
      placeholder: "what is wrong with it",
      "aria-label": `What is wrong with the ${view.side}`,
    });
    const review = (decision: "accept" | "redo") => () =>
      void this.send(() => this.api.reviewPhoto(root, name, view.side, decision, note.value || null));
    return h(
      "figure",
      null,
      view.picture && view.state !== "requested"
        ? h("img", { src: url(view.picture), alt: `the ${view.side}, drawn`, class: "cut" })
        : h("div", { class: "cut empty" }, "not drawn yet"),
      h(
        "figcaption",
        null,
        `${view.side}: ${view.state === "accepted" ? "accepted" : view.state === "proposed" ? "look at it" : "to draw"}`,
      ),
      view.state !== "requested" && [
        view.state === "proposed" &&
          h(
            "button",
            { type: "button", class: "button", disabled: !idle, onclick: review("accept") },
            "Accept",
          ),
        note,
        h(
          "button",
          { type: "button", class: "button", disabled: !idle, onclick: review("redo") },
          "Draw again",
        ),
      ],
    );
  }
}

export const photoHref = (root: string, name: string): string =>
  `#/one/${encodeURIComponent(root)}/${encodeURIComponent(name)}`;
