import { type Files, json } from "../net/files";
import type { Artifact, PrepScene, SfmScene } from "../protocol.gen";
import { stem } from "../ui/format";
import type { Work } from "./work";

/** A photo of the capture, called by its frame's name in every step. */
export interface Photo {
  frame: string;
  artifact: Artifact;
  file: string;
}

/** What a step found out about a photo. */
export interface Mark {
  kind: "unused" | "flagged" | "cut";
  text: string;
}
const FLAGS = {
  empty: "the cut-out is empty",
  hull: "the cut-out does not fit the other photos",
  border: "the object touches the border",
  unposed: "it has no place, so training leaves it out",
};

const id = (a: Artifact) => `${a.id}:${a.rev}`;

/** The photos of the open work, in their order, with what the later steps say about each. */
export class Photos {
  all: Photo[] = [];
  readonly marks = new Map<string, Mark>();
  /** The part of each photo that holds the object: x0, y0, x1, y1 in units of the image size. */
  readonly boxes = new Map<string, number[]>();
  /** The mask of each photo. */
  readonly masks = new Map<string, Photo>();
  private readonly work: Work;
  private readonly files: Files;
  private readonly changed: () => void;
  private listed = "";
  private read = "";

  /** CHANGED runs when there is more to say about a photo. */
  constructor(work: Work, files: Files, changed: () => void) {
    this.work = work;
    this.files = files;
    this.changed = changed;
  }

  /** The run or dataset changed. */
  update(): void {
    const { work } = this;
    const [frames, masks] = ["frames", "masks"].map((role) =>
      work.having(role).filter((a) => a.status === "ok"),
    );
    const listed = [...frames, ...masks].map((a) => `${id(a)}/${a.resources.length}`).join();
    if (listed !== this.listed) {
      this.listed = listed;
      this.all = photos(frames);
      this.masks.clear();
      for (const mask of photos(masks)) this.masks.set(mask.frame, mask);
    }
    const last = (role: string) => work.having(role).findLast((a) => a.status === "ok");
    const [prep, sfm] = [last("prep"), last("sfm_model")];
    const read = [prep, sfm?.meta.final ? sfm : null, this.all.length].map((a) =>
      typeof a === "number" ? a : a && id(a),
    );
    if (read.join() === this.read) return;
    this.read = read.join();
    void this.mark(prep, sfm?.meta.final ? sfm : undefined, this.read);
  }

  of(frame: string | null): Photo | undefined {
    return this.all.find((p) => p.frame === frame);
  }

  /** The address of the photo of FRAME, LONG pixels on its long side, or null. */
  url(frame: string | null, long: number): string | null {
    const photo = this.of(frame);
    return photo ? this.files.url(photo.artifact, photo.file, long) : null;
  }

  /** The address of PHOTO as it was saved. */
  file({ artifact, file }: Photo): string {
    return this.files.url(artifact, file);
  }

  private async mark(prep: Artifact | undefined, sfm: Artifact | undefined, read: string): Promise<void> {
    const marks = new Map<string, Mark>();
    const boxes = new Map<string, number[]>();
    const small: Photo[] = []; // what a dataset without its photos still has
    try {
      if (sfm) {
        const placed = new Set((await json<SfmScene>(this.files, sfm)).cameras.map((c) => stem(c.name)));
        for (const { frame } of this.all)
          if (!placed.has(frame)) marks.set(frame, { kind: "unused", text: FLAGS.unposed });
      }
      if (prep)
        for (const { name, flags, crop, thumb } of (await json<PrepScene>(this.files, prep)).frames) {
          if (thumb) small.push({ frame: name, artifact: prep, file: thumb });
          if (crop) boxes.set(name, crop);
          if (flags.includes("unposed")) marks.set(name, { kind: "unused", text: FLAGS.unposed });
          else if (flags.length)
            marks.set(name, { kind: "flagged", text: `to check: ${flags.map((f) => FLAGS[f]).join(", ")}` });
          else if (this.masks.has(name)) marks.set(name, { kind: "cut", text: "cut out" });
        }
    } catch (error) {
      console.warn("The photos have no marks:", error); // the step's own view says what is wrong
      return;
    }
    if (read !== this.read) return;
    if (!this.all.length && prep) this.all = small;
    for (const [mine, found] of [
      [this.marks, marks],
      [this.boxes, boxes],
    ] as [Map<string, unknown>, Map<string, unknown>][]) {
      mine.clear();
      for (const [frame, value] of found) mine.set(frame, value);
    }
    this.changed();
  }
}

const photos = (artifacts: Artifact[]): Photo[] =>
  artifacts
    .flatMap((artifact) => artifact.resources.map((r) => ({ frame: stem(r.name), artifact, file: r.name })))
    .sort((a, b) => a.frame.localeCompare(b.frame, "en", { numeric: true }));
