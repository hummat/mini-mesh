import { h } from "./dom";
import { icon } from "./icons";

const WAIT_MS = 450;
const QUIET_MS = 1200;
const LEAVE_MS = 150; // for the way from a control to its explanation

/** An info button that explains the control called NAME with TEXT. */
export const why = (name: string, text: string): HTMLButtonElement =>
  h(
    "button",
    { type: "button", class: "why", "aria-label": `About ${name}`, "data-tip": text, "data-explains": "" },
    icon("info"),
  );

/** NAME as its own info button, where a table has no room for another; plain when there is no TEXT. */
export const term = (name: string, text: string | null | undefined): HTMLElement | string =>
  text ? h("button", { type: "button", class: "term", "data-tip": text, "data-explains": "" }, name) : name;

/** TEXT with the value a control has when nobody changes it, and the FLAG of the command line. */
export const withDefault = (text: string, value: string, flag?: string): string =>
  `${text}\nDefault: ${value}${flag ? `\n${flag}` : ""}`;

let made = 0;

/** CONTROL below its NAME, which TEXT explains; END stands beside the name. */
export function field(name: string, text: string, control: HTMLElement, end?: HTMLElement): HTMLElement {
  control.id ||= `field-${++made}`;
  return h(
    "div",
    { class: `field${end ? " range" : ""}` },
    h("div", { class: "title" }, h("label", { for: control.id }, name), why(name, text)),
    control,
    end,
  );
}

/** A check BOX beside its NAME, which TEXT explains. */
export const checkField = (name: string, text: string, box: HTMLInputElement): HTMLElement =>
  h("div", { class: "title" }, h("label", { class: "check" }, box, name), why(name, text));

/**
 * Show what `data-tip` says and the key in `data-hotkey` beside the control under the pointer or in focus. What only
 * explains (`data-explains`) also opens with a tap, and the pointer may go onto it.
 */
export function initTips(): void {
  let shown: { el: HTMLElement; target: HTMLElement } | null = null;
  let timer = 0;
  /** A control that was just pressed needs no words, nor does what takes its place under the pointer. */
  let pressed = Number.NEGATIVE_INFINITY;
  /** What was explained when the press began that a click is about to end. */
  let before: HTMLElement | null = null;
  const explains = (target: HTMLElement | null | undefined) => target?.dataset.explains !== undefined;
  const hide = () => {
    clearTimeout(timer);
    shown?.el.remove();
    shown?.target.removeAttribute("aria-describedby");
    shown = null;
  };
  const place = (target: HTMLElement, el: HTMLElement) => {
    const [at, box] = [target.getBoundingClientRect(), el.getBoundingClientRect()];
    const left = Math.min(innerWidth - box.width - 6, at.x + at.width / 2 - box.width / 2);
    const under = at.bottom + 6 + box.height < innerHeight;
    el.style.left = `${Math.max(6, left)}px`;
    el.style.top = `${under ? at.bottom + 6 : Math.max(6, at.y - box.height - 6)}px`;
  };
  const show = (target: HTMLElement) => {
    hide();
    if (!target.isConnected) return;
    const { tip, hotkey } = target.dataset;
    const el = h(
      "div",
      { class: `tip${explains(target) ? " long" : ""}`, id: "tip", role: "tooltip", popover: "manual" },
      tip,
      ...(hotkey ?? "")
        .split(" ")
        .filter(Boolean)
        .map((k) => h("kbd", null, k)),
    );
    (target.closest("dialog") ?? document.body).append(el); // a modal dialog hides the rest from screen readers
    el.showPopover();
    place(target, el);
    if (tip && tip !== target.ariaLabel) target.setAttribute("aria-describedby", el.id);
    shown = { el, target };
  };
  const later = (run: () => void, wait: number) => {
    clearTimeout(timer);
    timer = window.setTimeout(run, wait);
  };
  const of = (target: EventTarget | null) =>
    target instanceof Element ? target.closest<HTMLElement>("[data-tip]") : null;
  document.addEventListener("pointerover", (e) => {
    if (e.pointerType === "touch") return;
    const target = of(e.target);
    if (shown && (target === shown.target || shown.el.contains(e.target as Node))) return clearTimeout(timer);
    if (explains(shown?.target)) later(hide, LEAVE_MS);
    else hide();
    if (target && (explains(target) || e.timeStamp - pressed >= QUIET_MS)) later(() => show(target), WAIT_MS);
  });
  document.addEventListener("focusin", (e) => {
    const target = of(e.target);
    if (target?.matches(":focus-visible")) later(() => show(target), explains(target) ? 0 : WAIT_MS / 2);
  });
  document.addEventListener("focusout", hide);
  document.addEventListener("click", (e) => {
    const target = of(e.target);
    if (target && explains(target) && target !== before) show(target);
    else if (explains(target)) hide();
    before = null;
  });
  document.addEventListener(
    "pointerdown",
    (e) => {
      if (shown?.el.contains(e.target as Node)) return; // to select its text
      pressed = e.timeStamp;
      before = shown?.target ?? null;
      hide();
    },
    { capture: true },
  );
  document.addEventListener(
    "keydown",
    (e) => {
      const target = shown?.target ?? null;
      if ((e.key === "Enter" || e.key === " ") && explains(target)) {
        before = target;
        return;
      }
      hide();
      if (e.key !== "Escape" || !explains(target)) return;
      e.preventDefault(); // the dialog or menu around it stays open
      e.stopPropagation();
    },
    { capture: true },
  );
  for (const type of ["wheel", "scroll"])
    document.addEventListener(
      type,
      (e) => {
        if (!shown || shown.el.contains(e.target as Node)) return;
        // The browser scrolls to what the Tab key reaches.
        if (type === "scroll" && shown.target.matches(":focus-visible")) place(shown.target, shown.el);
        else hide();
      },
      { capture: true, passive: true },
    );
}
