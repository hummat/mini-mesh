import { type Child, h } from "./dom";
import { icon } from "./icons";
import { themeButton } from "./theme";

/** The bar over every page: the way home and NAME on the left, MIDDLE, and END before the theme button. HOME is
 * false in an export, which has no gallery to go back to. */
export function topBar(home: boolean, name: Child, middle: Child, ...end: Child[]): HTMLElement {
  return h(
    "header",
    { class: "top" },
    h(
      "div",
      { class: "whose" },
      home &&
        h(
          "a",
          { href: "#/", class: "brand", title: "Everything made so far" },
          icon("home"),
          h("span", null, "mini-mesh"),
        ),
      name,
    ),
    middle,
    h("div", { class: "end" }, end, themeButton()),
  );
}
