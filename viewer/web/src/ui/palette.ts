import { fill, h } from "./dom";

/** Something the page can do or a setting it can open, found by its words. */
export interface Command {
  label: string;
  hint?: string;
  /** More that a search may name, such as what a setting does. */
  about?: string;
  run: () => void;
}

const MOST = 60; // rows shown at once; more words narrow them down

/** Search COMMANDS by typing; Enter runs the chosen one. */
export function palette(commands: Command[]): void {
  let found: Command[] = [];
  let at = 0;
  const list = h("div", { role: "listbox", id: "palette-list", "aria-label": "Found" });
  const input = h("input", {
    type: "search",
    role: "combobox",
    placeholder: "Search settings and actions",
    "aria-label": "Search settings and actions",
    "aria-expanded": "true",
    "aria-controls": "palette-list",
    oninput: () => search(),
  });
  const box = h("dialog", { class: "palette", "aria-label": "Search" }, input, list);
  const run = (command: Command | undefined) => {
    if (!command) return;
    box.close();
    command.run();
  };
  const mark = () => {
    [...list.children].forEach((row, i) => {
      row.setAttribute("aria-selected", String(i === at));
    });
    const row = list.children[at];
    if (row) input.setAttribute("aria-activedescendant", row.id);
    row?.scrollIntoView({ block: "nearest" });
  };
  const search = () => {
    const words = input.value.toLowerCase().split(/\s+/).filter(Boolean);
    const text = (c: Command) => `${c.label} ${c.hint ?? ""} ${c.about ?? ""}`.toLowerCase();
    found = commands.filter((c) => words.every((w) => text(c).includes(w)));
    // What is named like the search comes before what only mentions it.
    const named = (c: Command) => (c.label.toLowerCase().includes(words[0] ?? "") ? 0 : 1);
    found = found.sort((a, b) => named(a) - named(b)).slice(0, MOST);
    at = 0;
    fill(
      list,
      found.map((command, i) =>
        h(
          "div",
          { role: "option", id: `palette-${i}`, onclick: () => run(command) },
          h("span", null, command.label),
          command.hint && h("small", { class: "hint" }, command.hint),
        ),
      ),
      !found.length && h("p", { class: "hint" }, "Nothing found"),
    );
    mark();
  };
  box.addEventListener("keydown", (e) => {
    if (e.key === "Enter") run(found[at]);
    else if (e.key === "ArrowDown") at = Math.min(at + 1, found.length - 1);
    else if (e.key === "ArrowUp") at = Math.max(at - 1, 0);
    else return;
    e.preventDefault();
    mark();
  });
  box.addEventListener("click", (e) => {
    if (e.target === box) box.close();
  });
  box.addEventListener("close", () => box.remove());
  document.body.append(box);
  search();
  box.showModal();
}
