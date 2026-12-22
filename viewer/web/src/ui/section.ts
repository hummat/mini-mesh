import { type Child, h } from "./dom";
import { icon } from "./icons";

const FOLDED = "mm-folded";
const stored = JSON.parse(localStorage.getItem(FOLDED) ?? "{}") as Record<string, boolean>;

export interface Section {
  el: HTMLDetailsElement;
  /** Says TEXT at the end of the section's title. */
  end: (text: Child) => void;
  title: (text: string) => void;
}

/** A part of the details that folds; whether it is open is remembered under KEY. */
export function section(key: string, title: string, body: Child | Child[], open = true): Section {
  const name = h("span", null, title);
  const end = h("span", { class: "end" });
  const el = h(
    "details",
    {
      class: "sec",
      "data-section": key,
      open: stored[key] ?? open,
      ontoggle: () => {
        if (el.open === (stored[key] ?? open)) return;
        stored[key] = el.open;
        localStorage.setItem(FOLDED, JSON.stringify(stored));
      },
    },
    h("summary", null, icon("chevron-right"), name, end),
    h("div", null, body),
  );
  return {
    el,
    end: (text) => end.replaceChildren(...(text ? [text as Node | string] : [])),
    title: (text) => {
      name.textContent = text;
    },
  };
}
