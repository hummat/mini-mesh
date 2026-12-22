export type Child = Node | string | number | null | undefined | false;

/** An element with properties and children; `class` and `data-*`/`aria-*` keys become attributes. */
export function h<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  props: Record<string, unknown> | null = null,
  ...children: (Child | Child[])[]
): HTMLElementTagNameMap[K] {
  const element = document.createElement(tag);
  for (const [key, value] of Object.entries(props ?? {})) {
    if (value === undefined || value === null) continue;
    if (key === "class" || key === "for" || key === "role" || key.includes("-"))
      element.setAttribute(key, String(value));
    else if (key.startsWith("on"))
      element.addEventListener(key.slice(2).toLowerCase(), value as EventListener);
    else (element as unknown as Record<string, unknown>)[key] = value;
  }
  element.append(...nodes(children));
  return element;
}

function nodes(children: (Child | Child[])[]): (Node | string)[] {
  return children
    .flat()
    .filter((c) => c !== null && c !== undefined && c !== false)
    .map((c) => (typeof c === "number" ? String(c) : (c as Node | string)));
}

export function fill(element: Element, ...children: (Child | Child[])[]): void {
  element.replaceChildren(...nodes(children));
}

const drawn = new WeakMap<Element, string>();

/** Fill BOX when STATE is not what it was last filled for, so that its controls keep the focus. */
export function redraw(box: Element, state: string, make: () => (Child | Child[])[] | Child): void {
  if (drawn.get(box) === state) return;
  drawn.set(box, state);
  fill(box, ...[make()].flat(1));
}

/** The value of a CSS custom property in the current theme. */
export const css = (name: string): string =>
  getComputedStyle(document.documentElement).getPropertyValue(name).trim();

/** A group of mutually exclusive buttons. */
export function segmented<T extends string>(
  label: string,
  options: readonly { key: T; label: string; title?: string; hint?: string }[],
  value: T,
  onPick: (key: T) => void,
): { el: HTMLElement; set: (key: T) => void } {
  const buttons = options.map((o) =>
    h(
      "button",
      {
        type: "button",
        "data-tip": o.title,
        "data-hotkey": o.hint,
        onclick: () => onPick(o.key),
        "data-key": o.key,
      },
      o.label,
    ),
  );
  const set = (key: T) => {
    for (const b of buttons) b.setAttribute("aria-pressed", String(b.dataset.key === key));
  };
  set(value);
  return { el: h("div", { class: "segmented", role: "group", "aria-label": label }, buttons), set };
}
