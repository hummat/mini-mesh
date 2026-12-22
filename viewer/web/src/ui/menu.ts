import { h } from "./dom";
import { icon } from "./icons";

/** A button that opens CONTENT above it; a choice, Escape or a press elsewhere closes it. */
export function menu(
  name: string,
  image: string,
  content: Node,
): { el: HTMLElement; say: (text: string) => void } {
  const text = h("span", null, name);
  const summary = h("summary", null, icon(image), text, icon("chevron-up"));
  const close = () => {
    el.open = false;
  };
  const el = h(
    "details",
    {
      class: "menu",
      onkeydown: (e: KeyboardEvent) => {
        if (e.key !== "Escape" || !el.open) return;
        close();
        summary.focus();
      },
      onclick: (e: MouseEvent) => {
        if ((e.target as Element).closest(".segmented button")) close();
      },
      ontoggle: () => {
        const change = el.open ? document.addEventListener : document.removeEventListener;
        change.call(document, "pointerdown", outside as EventListener);
      },
    },
    summary,
    h("div", { class: "pop" }, content),
  );
  const outside = (e: PointerEvent) => {
    if (!el.contains(e.target as Node)) close();
  };
  return {
    el,
    say: (value) => {
      text.textContent = `${name}: ${value}`;
    },
  };
}
