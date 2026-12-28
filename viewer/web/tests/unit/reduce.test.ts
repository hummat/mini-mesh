import { describe, expect, it } from "vitest";
import type { Artifact, AttemptState, Event } from "../../src/protocol.gen";
import { activeStage, MAX_POINTS, reduce } from "../../src/state/reduce";

const STAGES = ["video", "sfm", "process", "train", "export", "score"] as const;

function start(): AttemptState {
  return {
    run: "r",
    attempt: 2,
    seq: 0,
    status: "running",
    exit_code: null,
    reason: null,
    probe: null,
    progress: [],
    artifacts: [],
    errors: [],
    versions: {},
    train: null,
    scalars: [],
    checkpoints: [],
    snapshots_skipped: [],
    notices: [],
    stages: STAGES.map((stage) => ({ stage, state: "pending", started: null, ended: null, reason: null })),
  };
}

const event = (seq: number, type: Event["type"], data: unknown, more = {}): Event =>
  ({
    v: 1,
    run: "r",
    attempt: 2,
    seq,
    t: 1000 * seq,
    producer: "p",
    src: null,
    type,
    data,
    ...more,
  }) as Event;

const stage = (seq: number, name: string, state: string) =>
  event(seq, "stage", { stage: name, state, reason: null });

const progress = (seq: number, done: number) =>
  event(seq, "progress", { stage: "sfm", task: "register", done, total: 10, unit: "images" });

const model = (seq: number, rev: number) =>
  event(seq, "artifact", { id: "m", rev, role: "sfm_model", status: "ok" } as Artifact);

describe("reduce", () => {
  it("ignores events that a reconnect delivers again", () => {
    const state = start();
    const events = [stage(1, "sfm", "running"), progress(2, 3), model(3, 1)];
    for (const e of events) expect(reduce(state, e)).toBe("applied");
    const before = structuredClone(state);
    for (const e of events) expect(reduce(state, e)).toBe("ignored");
    expect(state).toEqual(before);
  });

  it("reports a gap and changes nothing, so that the caller can fetch the state", () => {
    const state = start();
    expect(reduce(state, stage(3, "sfm", "running"))).toBe("gap");
    expect(state).toEqual(start());
  });

  it("ignores events of an earlier attempt", () => {
    const state = start();
    expect(reduce(state, event(1, "stage", {}, { attempt: 1 }))).toBe("ignored");
    expect(state).toEqual(start());
  });

  it("keeps one progress entry per task and the newest revision of an artifact", () => {
    const state = start();
    for (const e of [progress(1, 3), progress(2, 7), model(3, 1), model(4, 2)]) reduce(state, e);
    expect(state.progress.map((p) => p.data.done)).toEqual([7]);
    expect(state.artifacts.map((a) => a.rev)).toEqual([2]);
  });

  it("marks an artifact as superseded only when the event names its revision", () => {
    const state = start();
    for (const e of [model(1, 1), model(2, 2), event(3, "artifact.superseded", { id: "m", rev: 1 })])
      reduce(state, e);
    expect(state.artifacts.map((a) => a.status)).toEqual(["ok"]);
    reduce(state, event(4, "artifact.superseded", { id: "m", rev: 2 }));
    expect(state.artifacts.map((a) => a.status)).toEqual(["superseded"]);
  });

  it("leaves the interrupted stage visible after a stop", () => {
    const state = start();
    const cancelled = event(3, "attempt", { state: "cancelled", exit_code: 143, reason: "stopped" });
    for (const e of [stage(1, "sfm", "done"), stage(2, "process", "running"), cancelled]) reduce(state, e);
    expect(state.status).toBe("cancelled");
    expect(activeStage(state)).toBe("process");
  });

  it("keeps a curve's course and its ends while a long training is followed", () => {
    const state = start();
    for (let i = 1; i <= MAX_POINTS + 1; i++)
      reduce(state, event(i, "scalars", { step: 10 * i, values: { loss: -i } }));
    const [loss] = state.scalars;
    expect(loss.steps.length).toBeLessThan(MAX_POINTS);
    expect([loss.steps[0], loss.steps.at(-1)]).toEqual([10, 10 * (MAX_POINTS + 1)]);
    expect(loss.values).toEqual(loss.steps.map((s) => -s / 10));
  });

  it("replaces a checkpoint's state when the trainer deletes it", () => {
    const state = start();
    [true, true, false].forEach((present, i) => {
      reduce(state, event(i + 1, "checkpoint", { step: i === 1 ? 200 : 100, present }));
    });
    expect(state.checkpoints).toEqual([
      { step: 100, present: false },
      { step: 200, present: true },
    ]);
  });
});
