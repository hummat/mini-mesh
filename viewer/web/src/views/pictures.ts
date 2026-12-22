import type { Api } from "../net/api";
import type { Files } from "../net/files";
import type { Artifact, Capture, Card } from "../protocol.gen";
import type { Gpu } from "../render/gpu";
import { loadModel, turntable } from "../render/model";
import type { Matrix } from "../scene/frames";
import { Work } from "../state/work";

/** The finished file of a result and where it lies in the display frame. */
export async function fileOf(
  api: Api,
  dataset: string,
  card: Card,
): Promise<{ artifact: Artifact; toDisplay: Matrix | null }> {
  for (const read of [card.run && (() => api.run(card.run!)), () => api.dataset(dataset)]) {
    if (!read) continue;
    const work = Work.of(await read());
    const artifact = work.all.find((a) => a.id === card.artifact);
    if (artifact) return { artifact, toDisplay: work.toDisplay(artifact.frame) };
  }
  throw new Error("The file of this result is gone.");
}

/** Makes the missing pictures of finished results one after the other, and stores them with the service. */
export class Pictures {
  private readonly api: Api;
  private readonly files: Files;
  private readonly gpu: Gpu;
  private readonly made: () => void;
  private readonly tried = new Set<string>();
  private readonly abort = new AbortController();
  private queue: { dataset: string; card: Card }[] = [];
  private working = false;

  /** MADE runs after a picture was stored. */
  constructor(api: Api, files: Files, gpu: Gpu, made: () => void) {
    this.api = api;
    this.files = files;
    this.gpu = gpu;
    this.made = made;
    document.addEventListener("visibilitychange", this.next);
  }

  /** What CAPTURES lack a picture of; what failed once is left alone until the page is opened again. */
  want(captures: Capture[]): void {
    this.queue = captures.flatMap((c) =>
      c.runs
        .filter((r) => r.upload && r.artifact && !r.picture && !this.tried.has(r.result))
        .map((card) => ({ dataset: c.dataset, card })),
    );
    void this.next();
  }

  stop(): void {
    this.abort.abort();
    document.removeEventListener("visibilitychange", this.next);
  }

  private readonly next = async (): Promise<void> => {
    const { signal } = this.abort;
    if (this.working || document.hidden || signal.aborted) return;
    const job = this.queue.shift();
    if (!job) return;
    this.working = true;
    this.tried.add(job.card.result);
    try {
      const { artifact, toDisplay } = await fileOf(this.api, job.dataset, job.card);
      signal.throwIfAborted();
      const model = await loadModel(this.files, this.gpu, artifact, toDisplay, { signal });
      try {
        const picture = await turntable(model, this.gpu, signal);
        await this.api.storePicture(job.card.result, picture);
      } finally {
        model.dispose();
      }
      if (!signal.aborted) this.made();
    } catch (error) {
      // The card keeps the photo of the capture; opening the result says what is wrong with it.
      if (!signal.aborted) console.warn(`No picture of ${job.card.name}:`, error);
    }
    this.working = false;
    void this.next();
  };
}
