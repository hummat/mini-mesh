import type { Api } from "../net/api";
import type { Files } from "../net/files";
import type { Capture, Card } from "../protocol.gen";
import type { Gpu } from "../render/gpu";
import { Pictures } from "../views/pictures";

const BUSY_MS = 3000; // while a run goes on
const QUIET_MS = 15000; // a run may be started elsewhere

/** A result, or a capture without one, with where it belongs. */
export interface Item {
  capture: Capture;
  card: Card | null;
}

/** Everything that was filmed and made, kept up to date for as long as the page is open. */
export class Scans {
  /** Null until the first answer. */
  captures: Capture[] | null = null;
  /** Why there is no list. */
  problem: string | null = null;
  private readonly api: Api;
  private readonly pictures: Pictures;
  private readonly listeners = new Set<() => void>();
  private timer = 0;

  constructor(api: Api, files: Files, gpu: Gpu) {
    this.api = api;
    this.pictures = new Pictures(api, files, gpu, () => void this.refresh());
    document.addEventListener("visibilitychange", () => !document.hidden && void this.refresh());
  }

  get items(): Item[] {
    return (this.captures ?? []).flatMap((capture): Item[] =>
      capture.runs.length ? capture.runs.map((card) => ({ capture, card })) : [{ capture, card: null }],
    );
  }

  /** What runs now. */
  get running(): Item | null {
    return this.items.find(({ card }) => card?.status === "running") ?? null;
  }

  /** Call LISTENER after every change; returns the clean-up. */
  watch(listener: () => void): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  async refresh(): Promise<void> {
    clearTimeout(this.timer);
    try {
      const { captures } = await this.api.gallery();
      const changed = JSON.stringify(captures) !== JSON.stringify(this.captures);
      this.captures = captures;
      if (changed || this.problem) {
        this.problem = null;
        for (const listener of this.listeners) listener();
      }
    } catch (error) {
      this.problem = (error as Error).message;
      for (const listener of this.listeners) listener();
    }
    clearTimeout(this.timer); // of a refresh that ran at the same time
    if (!document.hidden)
      this.timer = window.setTimeout(
        () => void this.refresh(),
        this.running || this.problem ? BUSY_MS : QUIET_MS,
      );
  }

  /** Make the missing pictures of results while no other page needs the main viewport. */
  picture(on: boolean): void {
    this.pictures.want(on ? (this.captures ?? []) : []);
  }
}
