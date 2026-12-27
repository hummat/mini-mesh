// Pictures of a one-photo project, large enough to find mistakes in, and larger on a click.

import { dialog } from "../ui/dialog";
import { h } from "../ui/dom";

/** The longest side a trimmed picture is drawn with. */
const LONG = 2000;

/** The picture at URL without its empty margins, so that a small figure fills it. */
async function trim(url: string): Promise<HTMLCanvasElement> {
  const image = new Image();
  image.src = url;
  await image.decode();
  const { naturalWidth: width, naturalHeight: height } = image;
  const small = Math.min(1, 256 / Math.max(width, height));
  const probe = h("canvas", { width: Math.round(width * small), height: Math.round(height * small) });
  const seen = probe.getContext("2d", { willReadFrequently: true })!;
  seen.drawImage(image, 0, 0, probe.width, probe.height);
  const { data } = seen.getImageData(0, 0, probe.width, probe.height);
  let [left, top, right, bottom] = [probe.width, probe.height, -1, -1];
  for (let y = 0; y < probe.height; y++)
    for (let x = 0; x < probe.width; x++)
      if (data[(y * probe.width + x) * 4 + 3] > 8) {
        left = Math.min(left, x);
        right = Math.max(right, x);
        top = Math.min(top, y);
        bottom = Math.max(bottom, y);
      }
  if (right < 0) [left, top, right, bottom] = [0, 0, probe.width - 1, probe.height - 1];
  const margin = 0.04 * Math.max(right - left, bottom - top) + 1;
  const x = Math.max(0, (left - margin) / small);
  const y = Math.max(0, (top - margin) / small);
  const w = Math.min(width, (right + 1 + margin) / small) - x;
  const d = Math.min(height, (bottom + 1 + margin) / small) - y;
  const scale = Math.min(1, LONG / Math.max(w, d));
  const out = h("canvas", { width: Math.round(w * scale), height: Math.round(d * scale) });
  out.getContext("2d")!.drawImage(image, x, y, w, d, 0, 0, out.width, out.height);
  return out;
}

const trimmed = new Map<string, Promise<HTMLCanvasElement>>();

/** The masked photo at URL, trimmed to the figure. */
export function maskedPhoto(url: string, alt: string): HTMLElement {
  let found = trimmed.get(url);
  if (!found) {
    found = trim(url);
    trimmed.set(url, found);
  }
  const picture = () => {
    const canvas = h("canvas", { class: "side", role: "img", "aria-label": alt });
    void found.then((source) => {
      canvas.width = source.width;
      canvas.height = source.height;
      canvas.getContext("2d")!.drawImage(source, 0, 0);
    });
    return canvas;
  };
  return enlargeable(alt, picture(), picture);
}

/** A drawn side. */
export function drawnSide(url: string, alt: string): HTMLElement {
  const picture = () => h("img", { src: url, alt, class: "side" });
  return enlargeable(alt, picture(), picture);
}

function enlargeable(title: string, shown: HTMLElement, large: () => HTMLElement): HTMLElement {
  return h(
    "button",
    {
      type: "button",
      class: "enlarge",
      "aria-label": `Enlarge ${title}`,
      onclick: () => dialog(title, large()).classList.add("large"),
    },
    shown,
  );
}
