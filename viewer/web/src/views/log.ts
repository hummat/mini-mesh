import type { LogDelta } from "../protocol.gen";
import { h } from "../ui/dom";
import type { ViewContext } from "./view";

const KEEP = 2_000_000; // characters; older text leaves the page, not the file

/** The attempt's console output, following its end until the reader scrolls up. */
export class LogView {
  private readonly text = h("pre", { class: "log-text", tabIndex: 0, "aria-label": "Console output" });
  private readonly state = h("span", { class: "hint" });
  readonly el: HTMLElement;
  private readonly close: () => void;
  private at = 0;
  private length = 0;

  constructor(ctx: ViewContext) {
    const end = () => {
      this.text.scrollTop = this.text.scrollHeight;
    };
    this.el = h(
      "div",
      { class: "log-view" },
      h(
        "header",
        null,
        h("b", null, "Log"),
        this.state,
        h("span", { class: "grow" }),
        h("button", { type: "button", class: "quiet small", onclick: end }, "Jump to the end"),
        h("button", { type: "button", class: "quiet small", onclick: () => this.copy() }, "Copy all"),
      ),
      this.text,
    );
    const { run } = ctx.work;
    this.close =
      run && ctx.api
        ? ctx.api.log(run.summary.id, run.state.attempt, () => this.at, {
            message: (delta) => this.add(delta),
            connected: (state) => {
              this.state.textContent = state === "on" ? "" : "Reconnecting…";
            },
          })
        : () => {};
  }

  private add({ text, to }: LogDelta): void {
    if (to <= this.at) return; // replayed after a reconnect
    this.at = to;
    const box = this.text;
    const atEnd = box.scrollHeight - box.scrollTop - box.clientHeight < 40;
    // biome-ignore lint/suspicious/noControlCharactersInRegex: terminal colours start with ESC
    const uncoloured = text.replace(/\u001b\[[0-9;?]*[A-Za-z]/g, "");
    // Progress bars rewrite their line with carriage returns: keep what a terminal would show last.
    const plain = uncoloured.replace(/\r\n/g, "\n");
    box.append(...plain.split("\n").flatMap((line, i) => this.line(line, i > 0)));
    while (this.length > KEEP && box.firstChild) {
      this.length -= box.firstChild.textContent?.length ?? 0;
      box.firstChild.remove();
    }
    if (atEnd) box.scrollTop = box.scrollHeight;
  }

  private line(text: string, breaks: boolean): Node[] {
    const last = this.text.lastChild;
    const returns = text.lastIndexOf("\r");
    const visible = text.slice(returns + 1);
    if (!breaks && last instanceof Text) {
      const before = last.data;
      if (returns >= 0 && visible) last.data = before.startsWith("\n") ? `\n${visible}` : visible;
      else last.data += visible;
      this.length += last.data.length - before.length;
      return [];
    }
    const node = new Text((breaks ? "\n" : "") + visible);
    this.length += node.data.length;
    return [node];
  }

  private copy(): void {
    navigator.clipboard.writeText(this.text.textContent ?? "").then(
      () => {
        this.state.textContent = "Copied";
      },
      () => {
        this.state.textContent = "The browser did not allow copying";
      },
    );
  }

  dispose(): void {
    this.close();
  }
}
