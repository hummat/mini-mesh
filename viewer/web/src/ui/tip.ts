import { h } from "./dom";

const WAIT_MS = 450;
const QUIET_MS = 1200;

/** Show what `data-tip` says and the key in `data-hotkey` beside the control under the pointer or in focus. */
export function initTips(): void {
  let shown: HTMLElement | null = null;
  let timer = 0;
  /** A control that was just pressed needs no words, nor does what takes its place under the pointer. */
  let pressed = Number.NEGATIVE_INFINITY;
  const hide = () => {
    clearTimeout(timer);
    shown?.remove();
    shown = null;
  };
  const explain = (target: HTMLElement, wait: number) => {
    hide();
    timer = window.setTimeout(() => {
      if (!target.isConnected) return;
      const { tip, hotkey } = target.dataset;
      const el = h(
        "div",
        { class: "tip", role: "tooltip" },
        tip,
        ...(hotkey ?? "")
          .split(" ")
          .filter(Boolean)
          .map((k) => h("kbd", null, k)),
      );
      // Inside an open dialog, or it would lie behind it.
      (target.closest("dialog") ?? document.body).append(el);
      const [at, box] = [target.getBoundingClientRect(), el.getBoundingClientRect()];
      const left = Math.min(innerWidth - box.width - 6, at.x + at.width / 2 - box.width / 2);
      const under = at.bottom + 6 + box.height < innerHeight;
      el.style.left = `${Math.max(6, left)}px`;
      el.style.top = `${under ? at.bottom + 6 : at.y - box.height - 6}px`;
      shown = el;
    }, wait);
  };
  const of = (target: EventTarget | null) =>
    target instanceof Element ? target.closest<HTMLElement>("[data-tip]") : null;
  document.addEventListener("pointerover", (e) => {
    if (e.pointerType === "touch" || e.timeStamp - pressed < QUIET_MS) return;
    const target = of(e.target);
    if (target) explain(target, WAIT_MS);
    else hide();
  });
  document.addEventListener("focusin", (e) => {
    const target = of(e.target);
    if (target?.matches(":focus-visible")) explain(target, WAIT_MS / 2);
  });
  document.addEventListener("focusout", hide);
  document.addEventListener(
    "pointerdown",
    (e) => {
      pressed = e.timeStamp;
    },
    { capture: true },
  );
  for (const type of ["pointerdown", "keydown", "wheel"])
    document.addEventListener(type, hide, { capture: true, passive: true });
}
