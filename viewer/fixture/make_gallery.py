#!/usr/bin/env python3
"""Write a root with more in it than viewer/fixture/data, to work on the gallery.

    uv run python viewer/fixture/make_gallery.py OUT
    uv run mini-mesh-viewer --root OUT

It holds the fixture, and besides its run of `statue` one that differs in a setting and has a score,
and one that failed; the splat result without a run record; `bust`, a mesh of which no settings are
known; `unscanned`, photos that nothing has processed; and `rider`, a model `create.py` generated
from pictures. `live.py --gallery --running` serves it with a run in progress.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from make import BLOCK, HERE, TO_TRAIN, TOWER, write_glb
from mini_mesh_viewer import registry
from mini_mesh_viewer.journal import Sequencer
from mini_mesh_viewer.protocol import (
    AttemptData,
    AttemptEvent,
    AttemptRecord,
    RunRecord,
    RunSpec,
    dump,
)
from PIL import Image

FIRST = "20261221T120000Z-0f1c7e5a"  # the fixture's run
SCORED = "20261221T130000Z-1a2b3c4d"
FAILED = "20261221T140000Z-2b3c4d5e"
START = 1_797_858_000_000  # ms


def record_run(
    root: Path, run: str, start: int, name: str, faces: int, failure: str | None
) -> None:
    """Another run of the capture ROOT: it succeeds, with a score, or fails in training for the
    reason FAILURE."""
    run_dir = root / ".mini-mesh" / "runs" / run
    attempt = run_dir / "attempts" / "1"
    (attempt / "producers").mkdir(parents=True)
    spec = RunSpec(
        root="data",
        input="statue/images",
        mode="local",
        preset="unmasked",
        name=name,
        overrides={"export": {"target_num_faces": faces}},
    )
    (run_dir / "run.json").write_text(dump(RunRecord(run=run, created=start, spec=spec)))
    argv = ["/opt/mini-mesh/scripts/run.sh", "/data/statue/images", "train", "--preset"]
    argv += ["unmasked", "--name", name, "export", "--target-num-faces", str(faces)]
    record = AttemptRecord(
        run=run,
        attempt=1,
        created=start,
        argv=argv,
        mode="local",
        dataset="/data/statue",
        repo="/opt/mini-mesh",
        mini_mesh="v0.0.0-fixture",
    )
    (attempt / "attempt.json").write_text(dump(record))
    experiment = root / "train" / name / "neus-facto" / "run"
    experiment.mkdir(parents=True)
    (experiment / "config.yml").write_text(
        "method_name: neus-facto\ntrainer:\n  max_num_iterations: 20000\n  steps_per_save: 20000\n"
    )

    steps: list[tuple[str, dict]] = [("stage", {"stage": "train", "state": "running"})]
    if failure:
        failed = {"stage": "train", "state": "failed", "reason": failure}
        steps += [("stage", failed), ("exit", {"code": 1})]
    else:
        write_glb(experiment / "mesh.clean.glb", (BLOCK, TOWER), TO_TRAIN)
        mesh = str((experiment / "mesh.clean.glb").relative_to(root))
        offered = {"role": "mesh", "files": [mesh], "key": None, "meta": {}}
        steps += [
            ("stage", {"stage": "train", "state": "done"}),
            ("stage", {"stage": "export", "state": "running"}),
            ("artifact", offered),
            ("stage", {"stage": "export", "state": "done"}),
            ("exit", {"code": 0}),
        ]
        scores = attempt / "artifacts" / "scores" / "score"
        scores.mkdir(parents=True)
        metrics = {"geometry": {"chamfer_mm": 0.42}, "images": {"psnr": 24.1, "ssim": 0.91}}
        (scores / "metrics.json").write_text(json.dumps(metrics))
    records = [
        {"pv": 1, "producer": "run.sh", "pseq": i, "t": start + i * 60_000, "type": k, "data": d}
        for i, (k, d) in enumerate(steps, start=1)
    ]
    lines = "".join(json.dumps(r) + "\n" for r in records)
    (attempt / "producers" / "run.sh.4242.jsonl").write_text(lines)

    sequencer = Sequencer(attempt, run, root)
    sequencer.commit(AttemptEvent, "supervisor", AttemptData(state="started"), start)
    sequencer.poll(final=True)
    outcome = AttemptData(
        state="failed" if failure else "succeeded",
        exit_code=1 if failure else 0,
        reason="exit code 1" if failure else None,
    )
    sequencer.commit(AttemptEvent, "supervisor", outcome, records[-1]["t"])
    sequencer.close()
    (attempt / "log.txt").write_text("".join(f"{k} {json.dumps(d)}\n" for k, d in steps))


def own(root: Path, run: str) -> None:
    """Record the ended run RUN of `statue` under ROOT as started by this machine, so that it may
    be stopped, resumed and given a picture. Writes to $XDG_STATE_HOME."""
    dataset = root.resolve() / "statue"
    run_dir = dataset / ".mini-mesh" / "runs" / run
    fields = json.loads((run_dir / "attempts" / "1" / "attempt.json").read_text())
    spec = json.loads((run_dir / "run.json").read_text())["spec"]
    fields |= {
        "dataset": str(dataset),
        "spec": spec,
        "roots": [str(root.resolve())],
        "experiment": f"train/{spec['name']}/neus-facto/run",
        "token": "fixture",
        "outcome": {"state": "succeeded", "exit_code": 0},
        "told": True,
    }
    registry.save(registry.Launch.model_validate(fields))


def write_created(project: Path) -> None:
    """A project of scripts/create.py with one finished model."""
    made = project / "models" / "001"
    made.mkdir(parents=True)
    (project / "pictures").mkdir()
    for side, colour in (("back", (60, 60, 60)), ("front", (40, 130, 60))):
        Image.new("RGB", (64, 64), colour).save(project / "pictures" / f"{side}.png")
    for folder in (project, made):
        (folder / "create.json").write_text('{"views": []}')
    for name in ("raw.glb", "rider.generated.glb"):
        write_glb(made / name, (BLOCK, TOWER), TO_TRAIN)
    record = {"generated": True, "backend": "tripo", "times": {"total_s": 420.0}}
    (made / "rider.generated.json").write_text(json.dumps(record))


def write_gallery(out: Path) -> None:
    shutil.copytree(HERE / "data", out, dirs_exist_ok=True)
    write_created(out / "rider")
    statue = out / "statue"
    # The fixture's run names a preset that is none and an input run.sh would refuse.
    run_dir = statue / ".mini-mesh" / "runs" / FIRST
    for path in (run_dir / "run.json", run_dir / "attempts" / "1" / "attempt.json"):
        text = path.read_text().replace("object-draft", "unmasked")
        path.write_text(text.replace("statue/images_orig", "statue/images"))
    (statue / "train" / "statue" / "splatfacto" / "run" / "config.yml").write_text(
        "method_name: splatfacto\nmax_num_iterations: 30000\nsteps_per_save: 2000\n"
    )
    record_run(statue, SCORED, START, "statue-b", 20_000, None)
    record_run(statue, FAILED, START + 3_600_000, "statue-c", 90_000, "out of memory (made up)")
    pictures = sorted((statue / "images_orig").iterdir())[::8]
    for name in ("unscanned", "bust"):
        folder = out / name / "images"
        folder.mkdir(parents=True)
        for picture in pictures:
            shutil.copy(picture, folder / picture.name)
    write_glb(out / "bust" / "mesh.glb", (BLOCK,), np.eye(4))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("out", type=Path, help="a directory that is empty or does not exist")
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        parser.error(f"{args.out} is not empty")
    write_gallery(args.out)


if __name__ == "__main__":
    main()
