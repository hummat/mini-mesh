import type {
  Artifact,
  ArtifactMeta,
  AttemptState,
  AttemptSummary,
  DatasetDetail,
  Event,
  FrameEdge,
  RunDetail,
  RunSummary,
  SettingValue,
  StageStatus,
} from "../protocol.gen";
import { between, type Matrix } from "../scene/frames";
import { type Outcome, reduce, type Stage } from "./reduce";

const STAGE_OF_ROLE: Record<string, Stage> = {
  frames: "video",
  sharpness: "video",
  sfm_model: "sfm",
  masks: "process",
  object_bound: "process",
  transforms: "process",
  prep: "process",
  eval_image: "train",
  mesh_snapshot: "train",
  splat_snapshot: "train",
  video: "export",
  mesh: "export",
  point_cloud: "export",
  splat: "export",
  mesh_frame: "export",
  scores: "score",
};

export const meta = (artifact: Artifact): Partial<ArtifactMeta> => artifact.meta;

/** What is said of an export that the training has moved on from. */
export const OUTDATED = "from an earlier state of the training";

/** What the page has open: a run with one of its attempts, or a dataset processed elsewhere. */
export class Work {
  run: {
    summary: RunSummary;
    attempts: AttemptSummary[];
    state: AttemptState;
    settings: SettingValue[];
  } | null = null;
  dataset: DatasetDetail | null = null;

  static of(detail: RunDetail | DatasetDetail, datasetArtifacts: Artifact[] = []): Work {
    const work = new Work();
    if (detail.kind === "dataset") work.setDataset(detail);
    else {
      work.setRun(detail);
      work.inherited = datasetArtifacts;
    }
    return work;
  }

  /** Whether the data preview exists, for a dataset or for a run that skipped its processing. */
  prep: { id: string; state: DatasetDetail["prep"]; problem: string | null } | null = null;
  /** The dataset's artifacts, behind the stages the attempt skipped. */
  inherited: Artifact[] = [];

  setRun(detail: RunDetail): void {
    const { run: summary, attempts, state, settings } = detail;
    this.run = { summary, attempts, state, settings };
  }

  setDataset(detail: DatasetDetail): void {
    if (this.run) this.inherited = detail.artifacts;
    else this.dataset = detail;
    this.prep = { id: detail.dataset.id, state: detail.prep, problem: detail.prep_problem };
  }

  get id(): string {
    return this.run?.summary.id ?? this.dataset?.dataset.id ?? "";
  }

  get title(): string {
    return this.run?.summary.title ?? this.dataset?.dataset.title ?? "";
  }

  get live(): boolean {
    const status = this.run?.state.status;
    return status === "running" || status === "starting";
  }

  /** Events may still come: the run goes on, or what is left of it is being cleaned up. */
  get open(): boolean {
    return this.live || this.run?.state.status === "cleaning";
  }

  /** The artifacts in view, each at its newest revision. */
  get all(): Artifact[] {
    if (!this.run) return this.dataset?.artifacts ?? [];
    const own = this.run.state.artifacts;
    const roles = new Set(own.map((a) => a.role));
    const skipped = new Set(this.run.state.stages.filter((s) => s.state === "skipped").map((s) => s.stage));
    const theirs = this.inherited.filter((a) => skipped.has(STAGE_OF_ROLE[a.role]) && !roles.has(a.role));
    return [...own, ...theirs];
  }

  get edges(): FrameEdge[] {
    const edges = this.all.flatMap((a) => a.edges);
    const training = this.run?.state.train?.edge;
    return training ? [...edges, training] : edges;
  }

  /** The artifacts with one of ROLES. */
  having(...roles: string[]): Artifact[] {
    return this.all.filter((a) => roles.includes(a.role));
  }

  /** The transform from FRAME to the display frame; null when no artifact connects them. */
  toDisplay(frame: string | null): Matrix | null {
    return frame === null ? null : between(this.edges, frame, "display");
  }

  stage(stage: Stage): StageStatus | null {
    return this.run?.state.stages.find((s) => s.stage === stage) ?? null;
  }

  apply(event: Event): Outcome {
    return this.run ? reduce(this.run.state, event) : "ignored";
  }
}
