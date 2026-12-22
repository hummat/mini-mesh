/** Numbers as the preview and benchmark pages have always shown them. */
export const percent = (v: number | null): string =>
  v === null ? "–" : `${(100 * v).toFixed(v < 0.1 ? 2 : 1)}%`;
export const fixed = (v: number | null, digits = 3): string => (v === null ? "–" : v.toFixed(digits));
export const score = (v: number): string => (Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(3));
export const count = (v: number): string => Math.round(v).toLocaleString("en");

export function bytes(v: number): string {
  if (v >= 2 ** 30) return `${(v / 2 ** 30).toFixed(1)} GB`;
  if (v >= 2 ** 20) return `${(v / 2 ** 20).toFixed(1)} MB`;
  return `${Math.max(1, Math.round(v / 1024))} kB`;
}

export function duration(ms: number): string {
  const s = Math.max(0, Math.round(ms / 1000));
  const [hours, minutes] = [Math.floor(s / 3600), Math.floor(s / 60) % 60];
  if (hours) return `${hours} h ${String(minutes).padStart(2, "0")} min`;
  return minutes ? `${minutes} min ${String(s % 60).padStart(2, "0")} s` : `${s} s`;
}

export const date = (ms: number): string =>
  new Date(ms).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });

/** The file name without folder and suffix: how a frame is called in every stage. */
export const stem = (name: string): string => name.slice(name.lastIndexOf("/") + 1).replace(/\.[^.]+$/, "");

/** A flag as words: `--trainer.steps-per-save` is "Steps per save". */
export function settingName(flag: string): string {
  const words = flag.replace(/^--(.*\.)?/, "").replaceAll(/[-_]/g, " ");
  return words[0].toUpperCase() + words.slice(1);
}
