import type { Artifact, AttemptState, Event, ProgressEvent, StageStatus } from "../protocol.gen";

export type Stage = StageStatus["stage"];
export const STAGES: Stage[] = ["video", "sfm", "process", "train", "export", "score"];

/** What `reduce` did: `gap` means events are missing and the caller must fetch the state again. */
export type Outcome = "applied" | "ignored" | "gap";

/**
 * Apply EVENT to STATE in place. Events of another attempt and events already applied change nothing, so a
 * reconnect may replay any of them.
 */
export function reduce(state: AttemptState, event: Event): Outcome {
  if (event.run !== state.run || event.attempt !== state.attempt || event.seq <= state.seq) return "ignored";
  if (event.seq > state.seq + 1) return "gap";
  state.seq = event.seq;
  switch (event.type) {
    case "attempt": {
      const { state: status, exit_code, reason } = event.data;
      state.status = status === "started" ? "running" : status;
      state.exit_code = exit_code;
      state.reason = reason;
      break;
    }
    case "stage": {
      const stage = state.stages.find((s) => s.stage === event.data.stage);
      if (!stage) break;
      stage.state = event.data.state;
      stage.reason = event.data.reason;
      if (event.data.state === "running") {
        stage.started = event.t;
        stage.ended = null;
      } else stage.ended = event.t;
      break;
    }
    case "progress": {
      const same = (p: ProgressEvent) => p.data.stage === event.data.stage && p.data.task === event.data.task;
      const at = state.progress.findIndex(same);
      if (at < 0) state.progress.push(event);
      else state.progress[at] = event;
      break;
    }
    case "video.probe":
      state.probe = event.data;
      break;
    case "artifact": {
      const at = state.artifacts.findIndex((a) => a.id === event.data.id && a.rev === event.data.rev);
      if (at < 0) state.artifacts.push(event.data);
      else state.artifacts[at] = event.data;
      break;
    }
    case "artifact.superseded":
      supersede(state.artifacts, event.data.id, event.data.rev);
      break;
    case "versions":
      Object.assign(state.versions, event.data);
      break;
    case "producer.error":
      state.errors.push(event.data);
      break;
  }
  return "applied";
}

export function supersede(artifacts: Artifact[], id: string, rev: number): void {
  for (const artifact of artifacts) {
    if (artifact.id === id && artifact.rev === rev) artifact.status = "superseded";
  }
}

/** The newest revision of each artifact, in the order they first appeared. */
export function latest(artifacts: Artifact[]): Artifact[] {
  const newest = new Map<string, Artifact>();
  for (const artifact of artifacts) {
    const known = newest.get(artifact.id);
    if (!known || artifact.rev > known.rev) newest.set(artifact.id, artifact);
  }
  return [...newest.values()];
}

/** The stage to look at: the running one, else the one that ended the attempt, else the last that finished. */
export function activeStage(state: AttemptState): Stage | null {
  const last = (test: (s: StageStatus) => boolean) => state.stages.filter(test).at(-1)?.stage;
  return (
    last((s) => s.state === "running") ??
    last((s) => s.state === "failed") ??
    last((s) => s.state === "done") ??
    null
  );
}
