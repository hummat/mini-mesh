import type { Artifact, AttemptState, Event, ProgressEvent, Series, StageStatus } from "../protocol.gen";

export type Stage = StageStatus["stage"];
export const STAGES: Stage[] = ["video", "sfm", "process", "train", "export", "score"];

/** Points a curve may reach before it is thinned to half of that, evenly, as the service does. */
export const MAX_POINTS = 4000;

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
      // A higher revision replaces the last, as in the service's own snapshots.
      const at = state.artifacts.findIndex((a) => a.id === event.data.id);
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
    case "train.config":
      state.train = event.data;
      break;
    case "scalars":
      for (const [name, value] of Object.entries(event.data.values)) {
        let series = state.scalars.find((s) => s.name === name);
        if (!series) {
          series = { name, steps: [], values: [] };
          state.scalars.push(series);
        }
        series.steps.push(event.data.step);
        series.values.push(value);
        if (series.steps.length > MAX_POINTS) thin(series, MAX_POINTS / 2);
      }
      break;
    case "checkpoint": {
      const at = state.checkpoints.findIndex((c) => c.step === event.data.step);
      if (at < 0) state.checkpoints.push(event.data);
      else state.checkpoints[at] = event.data;
      break;
    }
    case "snapshot.skipped":
      state.snapshots_skipped.push(event.data);
      break;
    case "notice":
      state.notices.push(event.data.text);
      break;
    case "producer.error":
      state.errors.push(event.data);
      break;
  }
  return "applied";
}

/** Leave COUNT points of SERIES, the first and the last among them. */
function thin(series: Series, count: number): void {
  const last = series.steps.length - 1;
  const keep = Array.from({ length: count }, (_, i) => Math.round((i * last) / (count - 1)));
  series.steps = keep.map((i) => series.steps[i]);
  series.values = keep.map((i) => series.values[i]);
}

export function supersede(artifacts: Artifact[], id: string, rev: number): void {
  for (const artifact of artifacts) {
    if (artifact.id === id && artifact.rev === rev) artifact.status = "superseded";
  }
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
