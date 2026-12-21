"""The run journal: merging producers, recovery and what readers get from it."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from mini_mesh_viewer.journal import Sequencer, Tail, ended, now, read_events, read_log, snapshot
from mini_mesh_viewer.protocol import AttemptData, Resource


FIXTURE = Path(__file__).resolve().parents[1] / "viewer" / "fixture" / "data"
_LOSS = {"step": 1, "values": {"loss": 1.0}}


def _attempt(dataset: Path) -> Path:
    attempt = dataset / ".mini-mesh" / "runs" / "r" / "attempts" / "1"
    (attempt / "producers").mkdir(parents=True)
    return attempt


def _write(attempt: Path, producer: str, *records: tuple[int, str, dict], first: int = 1) -> None:
    """Append (time, type, data) records to PRODUCER's file, numbered from FIRST."""
    with (attempt / "producers" / f"{producer}.1.jsonl").open("a") as file:
        for pseq, (t, kind, data) in enumerate(records, first):
            record = {"pv": 1, "producer": producer, "pseq": pseq, "t": t, "type": kind}
            file.write(json.dumps(record | {"data": data}) + "\n")


def _stage(t: int, stage: str, state: str) -> tuple[int, str, dict]:
    return t, "stage", {"stage": stage, "state": state}


def _progress(t: int, done: int) -> tuple[int, str, dict]:
    return t, "progress", {"stage": "sfm", "task": "mapping", "done": done}


def _sequencer(attempt: Path, dataset: Path) -> Sequencer:
    return Sequencer(attempt, "r", dataset)


def test_a_stage_ends_after_what_its_processes_reported(tmp_path: Path) -> None:
    attempt = _attempt(tmp_path)
    _write(attempt, "events", _progress(20, 1), _progress(30, 2))
    _write(attempt, "run.sh", _stage(10, "sfm", "running"), _stage(40, "sfm", "done"))
    _sequencer(attempt, tmp_path).poll()
    events = read_events(attempt)
    assert [e["t"] for e in events] == [10, 20, 30, 40]
    assert [e["seq"] for e in events] == [1, 2, 3, 4]


@pytest.mark.parametrize("stopped", [False, True])
def test_within_a_millisecond_a_stage_still_encloses_its_records(
    tmp_path: Path, stopped: bool
) -> None:
    attempt = _attempt(tmp_path)
    _write(attempt, "run.sh", _stage(10, "sfm", "running"))
    if stopped:  # the sequencer that goes on knows run.sh's file before the other one
        _sequencer(attempt, tmp_path).poll()
    _write(attempt, "run.sh", _stage(20, "sfm", "done"), first=2)
    _write(attempt, "events", _progress(10, 1), _progress(20, 2))
    _sequencer(attempt, tmp_path).poll()
    told = [e["data"].get("state") or e["data"]["done"] for e in read_events(attempt)]
    assert told == ["running", 1, 2, "done"]


@pytest.mark.parametrize("name", ["journal.jsonl", "log.txt", "producers/events.1.jsonl"])
def test_linked_files_are_neither_read_nor_changed(tmp_path: Path, name: str) -> None:
    attempt = _attempt(tmp_path)
    outside = tmp_path / "outside"
    outside.write_text('{"seq": 1, "no": "event"}\nprivate')
    (attempt / name).symlink_to(outside)
    readers = {"journal.jsonl": read_events, "log.txt": read_log}
    if name in readers:
        with pytest.raises(OSError, match="symbolic link"):
            readers[name](attempt)
    if name == "journal.jsonl":
        with pytest.raises(OSError, match="symbolic link"):
            _sequencer(attempt, tmp_path)
    else:
        _sequencer(attempt, tmp_path).poll()
        assert "private" not in (attempt / "journal.jsonl").read_text()
    assert outside.read_text().endswith("private")


def test_a_record_newer_than_the_reading_waits_for_the_next_poll(tmp_path: Path) -> None:
    """Another producer may have written before it without being read yet."""
    attempt = _attempt(tmp_path)
    sequencer = _sequencer(attempt, tmp_path)
    _write(attempt, "events", _progress(now() + 500, 1))
    sequencer.poll()
    assert read_events(attempt) == []
    sequencer.poll(final=True)
    assert len(read_events(attempt)) == 1


def test_a_new_sequencer_goes_on_where_the_dead_one_stopped(tmp_path: Path) -> None:
    """It died in the middle of writing an event, and a producer in the middle of a record."""
    attempt = _attempt(tmp_path)
    _write(attempt, "run.sh", _stage(10, "sfm", "running"), _stage(20, "sfm", "done"))
    first = _sequencer(attempt, tmp_path)
    first.commit_attempt(AttemptData(state="started"))
    first.poll()
    first.close()
    journal = attempt / "journal.jsonl"
    whole = journal.read_bytes()
    journal.write_bytes(whole[:-25])
    _write(attempt, "run.sh", (30, "exit", {"code": 0}), first=3)
    with (attempt / "producers" / "sfm.sh.1.jsonl").open("w") as file:
        file.write('{"pv":1,"pro')
    assert [e["seq"] for e in read_events(attempt)] == [1, 2]  # readers skip the torn event

    second = _sequencer(attempt, tmp_path)
    second.poll()
    events = read_events(attempt)
    assert [e["seq"] for e in events] == [1, 2, 3]
    assert [e["data"]["state"] for e in events] == ["started", "running", "done"]
    assert second.exit_codes == {"run.sh": 0}
    third = _sequencer(attempt, tmp_path)
    third.poll()
    assert read_events(attempt) == events
    assert third.exit_codes == {"run.sh": 0}


def test_a_malformed_record_is_reported_once_and_stops_nothing(tmp_path: Path) -> None:
    attempt = _attempt(tmp_path)
    with (attempt / "producers" / "sfm.sh.1.jsonl").open("w") as file:
        file.write("not json\n")
    _write(attempt, "run.sh", _stage(10, "sfm", "running"))
    _sequencer(attempt, tmp_path).poll()
    _sequencer(attempt, tmp_path).poll()
    state = snapshot("r", attempt)
    assert [e.producer for e in state.errors] == ["sfm.sh.1.jsonl"]
    assert state.stages[1].state == "running"


def test_offers_under_one_key_become_revisions_across_restarts(tmp_path: Path) -> None:
    attempt = _attempt(tmp_path)
    offer = {"role": "transforms", "files": ["transforms.json"]}
    for round in (1, 2):
        (tmp_path / "transforms.json").write_text(json.dumps({"frames": [], "round": round}))
        _write(attempt, "run.sh", (round, "artifact", offer), first=round)
        sequencer = _sequencer(attempt, tmp_path)
        sequencer.poll()
        sequencer.close()
    (artifact,) = snapshot("r", attempt).artifacts
    assert (artifact.rev, artifact.status) == (2, "ok")
    assert isinstance(artifact.resources[0], Resource)

    gone = {"id": artifact.id, "rev": 2}
    _write(attempt, "web", (3, "artifact.superseded", gone))
    _sequencer(attempt, tmp_path).poll()
    assert snapshot("r", attempt).artifacts[0].status == "superseded"


def test_snapshot_and_tail_agree_with_the_journal(tmp_path: Path) -> None:
    attempt = _attempt(tmp_path)
    assert snapshot("r", attempt).status == "starting"
    sequencer = _sequencer(attempt, tmp_path)
    sequencer.commit_attempt(AttemptData(state="started"))
    tail = Tail(attempt)
    assert len(tail.read()) == 1
    _write(
        attempt, "run.sh",
        _stage(10, "video", "skipped"), _stage(20, "sfm", "running"),
        _progress(21, 1), _progress(22, 2), _stage(30, "sfm", "failed"),
    )  # fmt: skip
    sequencer.poll()
    assert [e["seq"] for e in tail.read()] == [2, 3, 4, 5, 6]
    assert tail.read() == []
    assert ended(attempt) is None
    sequencer.commit_attempt(AttemptData(state="failed", exit_code=7))
    state = snapshot("r", attempt)
    assert (state.seq, state.status, state.exit_code) == (7, "failed", 7)
    video, sfm, process = state.stages[:3]
    assert (video.state, process.state) == ("skipped", "pending")
    assert (sfm.state, sfm.started, sfm.ended) == ("failed", 20, 30)
    assert [p.data.done for p in state.progress] == [2]
    assert ended(attempt) == read_events(attempt)[-1]["t"]


def test_the_log_comes_in_whole_lines_without_terminal_codes(tmp_path: Path) -> None:
    log = tmp_path / "log.txt"
    log.write_bytes(b"\x1b[32mgreen\x1b[0m\n 10%\r 50%\r100%\nhalf a li")
    text, position = read_log(tmp_path)
    assert text == "green\n100%\n"
    with log.open("ab") as file:
        file.write("ne \u00e9\n".encode())
    assert read_log(tmp_path, position) == ("half a line \u00e9\n", log.stat().st_size)
    log.write_bytes(b"x" * 30)  # longer than what is asked for at once
    assert read_log(tmp_path, 0, 20) == ("x" * 20, 20)


def _training() -> dict:
    offer = {"run": "train/s/neus/run", "start_step": 0, "steps": 9000, "train_share": 0.9}
    offer |= {"channels": ["rgb"], "snapshots": "off", "snapshot_every": 1000}
    return offer | {"transform": [[1, 0, 0, 1], [0, 1, 0, 0], [0, 0, 1, 0]], "scale_factor": 2.0}


def test_mesh_snapshots_are_in_the_frame_of_the_training(tmp_path: Path) -> None:
    attempt = _attempt(tmp_path)
    shutil.copy(next(FIXTURE.rglob("mesh_010000.ply")), tmp_path / "mesh.ply")
    offer = {"role": "mesh_snapshot", "key": "snapshot/0", "files": ["mesh.ply"]}
    _write(attempt, "live", (10, "train.config", _training()), (20, "artifact", offer))
    _sequencer(attempt, tmp_path).poll(final=True)
    (artifact,) = snapshot("r", attempt).artifacts
    assert (artifact.status, artifact.problem) == ("ok", None)
    assert artifact.frame == "train/s/neus" and artifact.edges[0].matrix[0] == 2.0


def test_a_training_reads_no_transforms_from_outside(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset"
    attempt = _attempt(dataset)
    (tmp_path / "transforms.json").write_text('{"applied_transform": []}')
    (dataset / "transforms.json").symlink_to(tmp_path / "transforms.json")
    _write(attempt, "live", (10, "train.config", _training()), (20, "scalars", _LOSS))
    _sequencer(attempt, dataset).poll(final=True)
    state = snapshot("r", attempt)
    assert state.train is None and state.scalars[0].values == [1.0]  # and the run goes on
    assert ["transforms.json" in e.message for e in state.errors] == [True]


def test_a_snapshot_holds_the_training_so_far(tmp_path: Path) -> None:
    attempt = _attempt(tmp_path)
    offer = _training()
    metrics = [(20, "scalars", {"step": i, "values": {"loss": float(i)}}) for i in range(4999)]
    _write(
        attempt,
        "live",
        (10, "train.config", offer),
        *metrics,
        (30, "scalars", {"step": 4999, "values": {"loss": None, "psnr": 20.0}}),
        (31, "checkpoint", {"step": 2000, "present": True}),
        (32, "checkpoint", {"step": 4000, "present": True}),
        (33, "checkpoint", {"step": 2000, "present": False}),
        (34, "snapshot.skipped", {"step": 3000, "reason": "no time"}),
    )
    _sequencer(attempt, tmp_path).poll(final=True)
    state = snapshot("r", attempt)
    assert state.train is not None and state.train.edge is not None
    assert state.train.edge.matrix[:4] == [2.0, 0.0, 0.0, 2.0]
    loss, psnr = state.scalars
    assert (len(loss.steps), loss.steps[0], loss.steps[-1]) == (2000, 0, 4999)
    assert loss.values[-1] is None and psnr.values == [20.0]
    assert [(c.step, c.present) for c in state.checkpoints] == [(2000, False), (4000, True)]
    assert [s.reason for s in state.snapshots_skipped] == ["no time"]
