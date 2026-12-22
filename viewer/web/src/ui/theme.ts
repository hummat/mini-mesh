import { icon, iconButton } from "./icons";

const KEY = "mm-theme";
export type Theme = "dark" | "light";

const system = matchMedia("(prefers-color-scheme: dark)");
const listeners = new Set<() => void>();

/** What the page shows now. */
export const theme = (): Theme =>
  (document.documentElement.dataset.theme as Theme | undefined) ?? (system.matches ? "dark" : "light");

/** Apply the remembered theme, if any; without one the page follows the system. */
export function initTheme(): void {
  const stored = localStorage.getItem(KEY);
  if (stored === "dark" || stored === "light") document.documentElement.dataset.theme = stored;
  system.addEventListener("change", tell);
}

function toggle(): void {
  const next = theme() === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  localStorage.setItem(KEY, next);
  tell();
}

/** The button that switches the theme; both of its pictures are there and the stylesheet shows one. */
export const themeButton = (): HTMLElement => {
  const button = iconButton("sun", "Switch between light and dark", toggle, { class: "quiet square theme" });
  button.append(icon("moon"));
  return button;
};

export function onThemeChange(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

function tell(): void {
  for (const listener of listeners) listener();
}
