import type { Photos } from "../state/photos";
import { fill, h } from "../ui/dom";

/** What lies over a photo: its mask as a colour, all but the object covered, or nothing. */
export type Cut = "tint" | "out" | "off";

/** One photo as large as its part of the viewport allows, its mask over it. */
export class PhotoPane {
  readonly el = h("div", { class: "shot" });
  private readonly photos: Photos;
  private frame: string | null = null;
  cut: Cut = "off";
  /** Fill the view with the object. */
  near = false;

  constructor(photos: Photos) {
    this.photos = photos;
  }

  /** Whether it is known where the object is in the photo. */
  get canGoNear(): boolean {
    return this.photos.boxes.has(this.frame ?? "");
  }

  show(frame: string | null): void {
    this.frame = frame;
    const url = this.photos.url(frame, 1600);
    const mask = frame === null ? undefined : this.photos.masks.get(frame);
    const sheet = this.el.firstElementChild as HTMLElement | null;
    const image = sheet?.querySelector("img");
    if (!url) return fill(this.el);
    if (sheet && image?.getAttribute("src") === url) return this.dress(sheet, mask && this.photos.file(mask));
    const next = h("div");
    const picture = h("img", {
      alt: `Photo ${frame}`,
      onload: () => {
        const shape = String(picture.naturalWidth / picture.naturalHeight);
        this.el.style.setProperty("--shape", shape);
        if (this.frame === frame) this.el.replaceChildren(next); // the last photo stays until this one is there
      },
      onerror: () =>
        this.frame === frame && fill(this.el, h("p", { class: "bad" }, "The photo did not load.")),
    });
    next.append(picture);
    this.dress(next, mask && this.photos.file(mask));
    picture.src = url;
    if (!sheet) this.el.replaceChildren(next);
  }

  /** Show PICTURE, which is none of the photos. */
  showOther(picture: HTMLCanvasElement): void {
    if (picture.isConnected) return;
    this.el.style.setProperty("--shape", String(picture.width / picture.height));
    fill(this.el, h("div", null, picture));
  }

  private dress(sheet: HTMLElement, mask: string | undefined): void {
    sheet.querySelector("i")?.remove();
    if (mask && this.cut !== "off") {
      const whole = this.cut === "out" ? "linear-gradient(#fff 0 0), " : "";
      const cover = h("i", { class: this.cut === "out" ? "out" : "" });
      cover.style.maskImage = `${whole}url("${mask}")`;
      sheet.append(cover);
    }
    const box = this.near && this.photos.boxes.get(this.frame ?? "");
    sheet.classList.toggle("near", Boolean(box));
    if (!box) return;
    const [x0, y0, x1, y1] = box;
    sheet.style.setProperty("--x", `${50 * (x0 + x1)}%`);
    sheet.style.setProperty("--y", `${50 * (y0 + y1)}%`);
    sheet.style.setProperty("--closer", String(Math.min(6, 0.9 / Math.max(x1 - x0, y1 - y0))));
  }
}
