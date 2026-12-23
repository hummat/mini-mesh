import type { Photos } from "../state/photos";
import { fill, h } from "../ui/dom";
import { icon } from "../ui/icons";

const MARK = { unused: "minus", flagged: "triangle-alert", cut: "check" };
type Tab = "photos" | "check" | "own";

/** Below the viewport: every photo with what became of it, or what the open step has to put there. */
export class Strip {
  readonly el = h("div", { class: "film" });
  private readonly photos: Photos;
  private readonly pick: (frame: string) => void;
  private readonly tabs = h("div", { class: "side" });
  private readonly frames = h("div", { class: "frames", role: "group", "aria-label": "Photos" });
  private readonly place = h("div", { class: "grow" });
  private readonly buttons = new Map<string, HTMLButtonElement>();
  private tab: Tab = "photos";
  private own: { name: string; el: HTMLElement } | null = null;
  private drawn = "";
  private shown: string | null = null;

  constructor(photos: Photos, pick: (frame: string) => void) {
    this.photos = photos;
    this.pick = pick;
    this.el.append(this.tabs, this.frames, this.place);
    this.frames.addEventListener("keydown", this.walk);
    this.frames.addEventListener("focusin", (event) => this.stopAt(event.target as HTMLElement));
  }

  /** The step's own content, called NAME, comes first; null leaves the photos alone. */
  offer(own: { name: string; el: HTMLElement } | null): void {
    this.own = own;
    fill(this.place, own?.el);
    this.tab = own ? "own" : this.tab === "own" ? "photos" : this.tab;
    this.drawn = "";
  }

  /** Mark FRAME, the photo on show, and follow what is new about the others. */
  update(frame: string | null): void {
    const { all, marks } = this.photos;
    const own = this.own && !this.own.el.hidden ? this.own : null;
    this.el.hidden = !all.length && !own;
    const flagged = all.filter((p) => marks.get(p.frame)?.kind === "flagged").length;
    if ((this.tab === "own" && !own) || (this.tab === "check" && !flagged)) this.tab = "photos";
    if (!all.length) this.tab = "own";
    const drawn = `${all.length}|${this.tab}|${own?.name}|${[...marks].flat().map((m) => (typeof m === "string" ? m : m.kind))}`;
    if (drawn !== this.drawn) {
      this.drawn = drawn;
      this.draw(own?.name ?? null, flagged);
    }
    if (frame === this.shown) return;
    this.buttons.get(this.shown ?? "")?.removeAttribute("aria-current");
    this.shown = frame;
    this.mark();
  }

  /** Of all photos, the Tab key stops at BUTTON only. */
  private stopAt(button: HTMLElement | undefined): void {
    for (const other of this.buttons.values()) other.tabIndex = other === button ? 0 : -1;
  }

  /** The arrow keys go from photo to photo. */
  private readonly walk = (event: KeyboardEvent): void => {
    const all = [...this.buttons.values()].filter((b) => !b.hidden);
    const at = all.indexOf(document.activeElement as HTMLButtonElement);
    const to = { ArrowLeft: at - 1, ArrowRight: at + 1, Home: 0, End: all.length - 1 }[event.key];
    if (to === undefined) return;
    event.preventDefault();
    event.stopPropagation();
    all[to]?.focus();
    all[to]?.click();
  };

  private mark(): void {
    const button = this.buttons.get(this.shown ?? "");
    if (!this.frames.contains(document.activeElement))
      this.stopAt(button && !button.hidden ? button : [...this.buttons.values()].find((b) => !b.hidden));
    if (!button) return;
    button.setAttribute("aria-current", "true");
    const { frames } = this;
    const left = button.offsetLeft - frames.offsetLeft;
    if (left < frames.scrollLeft || left + button.offsetWidth > frames.scrollLeft + frames.clientWidth)
      frames.scrollLeft = left - frames.clientWidth / 2;
  }

  private draw(own: string | null, flagged: number): void {
    const { all, marks } = this.photos;
    const tab = (key: Tab, name: string, count?: number) =>
      h(
        "button",
        {
          type: "button",
          "aria-pressed": String(key === this.tab),
          onclick: () => {
            this.tab = key;
            this.update(this.shown);
          },
        },
        h("span", null, name),
        count !== undefined && h("span", null, count),
      );
    fill(this.tabs, [
      all.length > 0 && tab("photos", "Photos", all.length),
      flagged > 0 && tab("check", "To check", flagged),
      own !== null && tab("own", own),
    ]);
    this.frames.hidden = this.tab === "own";
    this.place.hidden = !this.frames.hidden;
    for (const [i, { frame }] of all.entries()) {
      const mark = marks.get(frame);
      const button = this.buttons.get(frame) ?? this.button(frame, i);
      button.hidden = this.tab === "check" && mark?.kind !== "flagged";
      button.className = `frame ${mark?.kind ?? ""}`;
      button.ariaLabel = `Photo ${frame}${mark ? `, ${mark.text}` : ""}`;
      button.dataset.tip = button.ariaLabel;
      button.querySelector(".icon")?.remove();
      if (mark) button.append(icon(MARK[mark.kind]));
      if (this.frames.children[i] !== button)
        this.frames.insertBefore(button, this.frames.children[i] ?? null);
    }
    this.mark();
  }

  private button(frame: string, index: number): HTMLButtonElement {
    const image = h("img", {
      src: this.photos.url(frame, 128),
      alt: "",
      loading: "lazy",
      onload: () => {
        // All photos of a capture have the same shape.
        if (index === 0)
          this.frames.style.setProperty("--shape", String(image.naturalWidth / image.naturalHeight));
      },
    });
    const button = h(
      "button",
      { type: "button", "data-frame": frame, onclick: () => this.pick(frame) },
      image,
    );
    this.buttons.set(frame, button);
    return button;
  }
}
