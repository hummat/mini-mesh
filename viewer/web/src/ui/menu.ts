import { type Child, fill, h } from "./dom";
import { icon } from "./icons";

export interface Menu {
  el: HTMLDetailsElement;
  /** Change what the button says. */
  say: (text: string) => void;
  close: () => void;
}

/**
 * A button that opens CONTENT, which is made anew each time when it is a function; a choice, Escape or a press
 * elsewhere closes it. A choice is a button, a link or a segmented group; a check box leaves the menu open.
 */
export function menu(
  name: string,
  image: string | null,
  content: Node | (() => Child[]),
  tip?: string,
): Menu {
  const text = h("span", { class: "cut" }, name);
  const summary = h(
    "summary",
    { "data-tip": tip, "aria-label": tip && !name ? tip : undefined },
    image && icon(image),
    name && text,
    name && icon("chevron-down"),
  );
  const pop = h("div", { class: "pop" }, typeof content === "function" ? null : content);
  const close = () => {
    el.open = false;
  };
  // Fixed to the window, because the bars around it clip what is higher than they are.
  const place = () => {
    const at = summary.getBoundingClientRect();
    const { width, height } = pop.getBoundingClientRect();
    const under = at.bottom + 4 + height < innerHeight || at.y < height;
    pop.style.left = `${Math.max(6, Math.min(innerWidth - width - 6, at.x))}px`;
    pop.style.top = `${under ? at.bottom + 4 : at.y - height - 4}px`;
  };
  const el = h(
    "details",
    {
      class: "menu",
      onkeydown: (e: KeyboardEvent) => {
        if (!el.open) return;
        if (e.key === "Escape") {
          close();
          summary.focus();
        } else if (e.key === "ArrowDown" || e.key === "ArrowUp") {
          const all = [...pop.querySelectorAll<HTMLElement>("button:not(:disabled), a, input")];
          const at = all.indexOf(document.activeElement as HTMLElement);
          const next = e.key === "ArrowDown" ? at + 1 : (at < 0 ? all.length : at) - 1;
          all[(next + all.length) % all.length]?.focus();
        } else return;
        e.preventDefault();
        e.stopPropagation();
      },
      ontoggle: () => {
        const change = el.open ? document.addEventListener : document.removeEventListener;
        change.call(document, "pointerdown", outside as EventListener);
        if (!el.open) return;
        if (typeof content === "function") fill(pop, content());
        place();
      },
    },
    summary,
    pop,
  );
  pop.addEventListener("click", (e) => {
    if ((e.target as Element).closest("button, a")) close();
  });
  const outside = (e: PointerEvent) => {
    if (!el.contains(e.target as Node)) close();
  };
  return {
    el,
    close,
    say: (value) => {
      text.textContent = value;
    },
  };
}

/** One choice in a menu; ON puts a tick before it. */
export const item = (
  label: string,
  run: () => void,
  {
    icon: image,
    key,
    on,
    disabled,
    tip,
  }: { icon?: string; key?: string; on?: boolean; disabled?: boolean; tip?: string } = {},
): HTMLElement =>
  h(
    "button",
    { type: "button", onclick: run, disabled, "aria-pressed": on, "data-tip": tip },
    image && icon(image),
    h("span", { class: "grow cut" }, label),
    on && icon("check"),
    key && h("kbd", null, key),
  );
