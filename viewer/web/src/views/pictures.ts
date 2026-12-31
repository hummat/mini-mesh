import type { Vector3 } from "three/webgpu";
import type { Api } from "../net/api";
import type { Files } from "../net/files";
import type { Artifact, Capture, Card } from "../protocol.gen";
import type { Gpu } from "../render/gpu";
import { FROM, frontOf, loadModel, turntable } from "../render/model";
import type { Matrix } from "../scene/frames";
import { Work } from "../state/work";

/** The finished file of a result, where it lies in the display frame, and which side of it is the front. */
export async function fileOf(
  api: Api,
  files: Files,
  dataset: string,
  card: Card,
): Promise<{ artifact: Artifact; toDisplay: Matrix | null; front: Vector3 }> {
  const [run, detail] = await Promise.all([
    card.run === null ? null : api.run(card.run),
    api.dataset(dataset),
  ]);
  // A run that skipped the cameras has its place in the world from the dataset.
  const work = run ? Work.of(run, detail.artifacts) : Work.of(detail);
  const artifact =
    work.all.find((a) => a.id === card.artifact) ?? detail.artifacts.find((a) => a.id === card.artifact);
  if (!artifact) throw new Error("The file of this result is gone.");
  const toDisplay = work.toDisplay(artifact.frame);
  return { artifact, toDisplay, front: toDisplay ? await frontOf(files, work) : FROM };
}

/** Makes the missing pictures of finished results one after the other, and stores them with the service. */
export class Pictures {
  private readonly api: Api;
  private readonly files: Files;
  private readonly gpu: Gpu;
  private readonly made: () => void;
  private readonly tried = new Set<string>();
  private abort = new AbortController();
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

  /** What CAPTURES lack a picture of; what failed once is left alone. Without any, the picture in the making stops. */
  want(captures: Capture[]): void {
    if (!captures.length) this.abort.abort();
    else if (this.abort.signal.aborted) this.abort = new AbortController();
    this.queue = captures.flatMap((c) =>
      c.runs
        .filter((r) => r.upload && r.artifact && !r.picture && !this.tried.has(r.result))
        .map((card) => ({ dataset: card.dataset, card })),
    );
    void this.next();
  }

  private readonly next = async (): Promise<void> => {
    const { signal } = this.abort;
    if (this.working || document.hidden || signal.aborted) return;
    const job = this.queue.shift();
    if (!job) return;
    this.working = true;
    this.tried.add(job.card.result);
    try {
      const { artifact, toDisplay, front } = await fileOf(this.api, this.files, job.dataset, job.card);
      signal.throwIfAborted();
      const model = await loadModel(this.files, this.gpu, artifact, toDisplay, { signal });
      try {
        const picture = await turntable(model, front, this.gpu, signal);
        await this.api.storePicture(job.card.result, picture);
      } finally {
        model.dispose();
      }
      if (!signal.aborted) this.made();
    } catch (error) {
      // The card keeps the photo of the capture; opening the result says what is wrong with it.
      if (signal.aborted) this.tried.delete(job.card.result);
      else console.warn(`No picture of ${job.card.name}:`, error);
    }
    this.working = false;
    void this.next();
  };
}
