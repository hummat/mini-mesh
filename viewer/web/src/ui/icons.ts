import { h } from "./dom";

// Lucide (ISC, public/icons/LICENSE.txt); only the ones in use are kept in src/icons.
const files = import.meta.glob<string>("../icons/*.svg", { query: "?raw", import: "default", eager: true });

/** The icon NAME, a file of src/icons, in the colour of the text around it. */
export function icon(name: string): HTMLElement {
  return h("span", { class: "icon", "aria-hidden": "true", innerHTML: files[`../icons/${name}.svg`] });
}

/** A button that shows only an icon; LABEL is its name and its tooltip. */
export function iconButton(
  name: string,
  label: string,
  onclick: () => void,
  props: Record<string, unknown> = {},
): HTMLButtonElement {
  return h(
    "button",
    { type: "button", class: "quiet square", "aria-label": label, title: label, onclick, ...props },
    icon(name),
  );
}
