import { h } from "./dom";

/** Open a modal dialog with TITLE; it removes itself when closed. */
export function dialog(
  title: string,
  ...content: (Node | string | null | undefined | false)[]
): HTMLDialogElement {
  const box = h(
    "dialog",
    { "aria-label": title },
    h(
      "header",
      null,
      h("h2", null, title),
      h("button", { type: "button", class: "quiet", "aria-label": "Close", onclick: () => box.close() }, "✕"),
    ),
    content,
  );
  box.addEventListener("close", () => box.remove());
  box.addEventListener("click", (e) => {
    if (e.target === box) box.close();
  });
  document.body.append(box);
  box.showModal();
  return box;
}
