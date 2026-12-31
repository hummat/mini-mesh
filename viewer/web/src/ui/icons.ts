import { h } from "./dom";
import { FORMS, type Form, formIcon } from "./forms";

// Lucide (ISC, public/icons/LICENSE.txt); only the ones in use are kept in src/icons.
const files = import.meta.glob<string>("../icons/*.svg", { query: "?raw", import: "default", eager: true });

/** The icon NAME, a file of src/icons, in the colour of the text around it. */
export function icon(name: string): HTMLElement {
  return h("span", { class: "icon", "aria-hidden": "true", innerHTML: files[`../icons/${name}.svg`] });
}

/** The sign and the name of FORM. */
export const formLabel = (form: Form): (HTMLElement | string)[] => [
  h("span", { class: "icon", "aria-hidden": "true", innerHTML: formIcon(form) }),
  FORMS[form].name,
];

/** A button that shows only an icon; LABEL is its name and its tip, which also gives the KEY that does the same. */
export function iconButton(
  name: string,
  label: string,
  onclick: () => void,
  { key, ...props }: Record<string, unknown> = {},
): HTMLButtonElement {
  return h(
    "button",
    {
      type: "button",
      class: "quiet square",
      "aria-label": label,
      "data-tip": label,
      "data-hotkey": key,
      onclick,
      ...props,
    },
    icon(name),
  );
}

/** A button with an icon and TEXT; TIP says more. */
export function textButton(
  name: string | null,
  text: string,
  onclick: () => void,
  { tip, key, ...props }: Record<string, unknown> = {},
): HTMLButtonElement {
  return h(
    "button",
    { type: "button", "data-tip": tip ?? (key ? "" : undefined), "data-hotkey": key, onclick, ...props },
    name && icon(name),
    text,
  );
}
