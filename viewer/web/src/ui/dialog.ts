import { h } from "./dom";
import { iconButton } from "./icons";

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
      iconButton("x", "Close", () => box.close()),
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
