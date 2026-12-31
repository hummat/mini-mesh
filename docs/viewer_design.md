# App design

Status: phases P1a, P1b, P2 and P3 are built (December 2026); P4 is design only. "Built differently" at the end of
section 1 lists where the code departs from the text.

Today you watch a reconstruction through three separate things: the Gradio web UI (`webui.py`) that starts it, the
`prep.html` page that `process` writes, and the benchmark page that compares finished meshes against ground truth.
None of them shows SfM while it registers frames, the neural field while it trains, or splats at all. This document
designs one browser app that covers the whole pipeline (start a run, watch every stage update live, inspect the
results at high quality) and replaces `webui.py`, `scripts/prep_viewer.{py,html}` and
`scripts/benchmark_viewer.{py,html}`. It supersedes issue #26 (dedicated viewers per artifact type).

The fixed decisions behind it: a TypeScript client on three.js's `WebGPURenderer` (WebGL2 fallback), Spark for splats,
a browser path tracer for stills, and a small Python backend that runs the pipeline, streams progress and renders the
live field from the training process. An optional server-side mode adds hardware ray tracing and DLSS, streamed over
WebRTC; it is NVIDIA-only and the only place proprietary SDKs are allowed. Everything else stays FOSS, and a one-file
static export stays for sharing results.

The design is written against mini-mesh `main` at `013cd68`, the sdfstudio fork at v0.11.3, the nerfstudio fork pinned
in `pyproject.toml` (`55a1f83`), and the preset consolidation of issue #53. Line references point
into those versions. Claims about third-party projects link their source; where a claim needs a build or a GPU run to
check, the text says so and the phase plan schedules a spike for it.

---

## 0. What exists today

| Piece | What it does | Where the new design takes it |
|---|---|---|
| `webui.py` (2211 lines, Gradio) | A ~90-field form mirroring every `run.sh` flag (`build_pipeline_argv`); `validate_run_argv` rejects `train --resume` with `--skip`/`--overwrite`; `PipelineRunner` runs one pipeline in its own process group (`start_new_session=True`, `stdbuf -oL`), streams merged stdout, stops with SIGTERM then SIGKILL after 5 s; `StageTracker` infers stage state by regex over `run.sh` banners; `find_mesh_artifacts` ranks outputs; `gr.Model3D` previews one mesh; local or Docker mode. | A detached run supervisor owns the process; the form becomes preset + typed overrides; stage state comes from structured records. |
| `scripts/prep_viewer.py` + `.html` | End of `process`: one HTML file with poses, SfM points (≤40k), mask-hull surface voxels (≤30k), object box, the fork's unit sphere, and a thumbnail per input frame with mask and hull outline, flagged `empty`/`hull`/`border`/`unposed`, worst first. three.js 0.169 from a CDN, data inlined. | `build()` stays as the producer; manifest and binary arrays split; the page becomes the Prep view and the reduced export. |
| `scripts/benchmark_viewer.py` + `.html` | Per scene, GT and every scored run in panes with one shared camera, placed by `benchmark.py score`'s alignment (z-up to y-up); score table; channels lit/base/metal/rough/normal map/clay/clay+nmap/normals (keys 1–8, GLSL `ShaderMaterial`); IBL only. | `build()` stays as the manifest producer; channels ported to TSL node materials; the page becomes the Compare view. |
| sdfstudio viewer bridge | `ViewerState.update_scene` after every step (`trainer.py:186`); ZMQ bridge + tornado WebSocket on 7007 to the hosted nerfstudio app; resolution from a ray budget (`viewer_utils.py:558–609`); renders aborted via `sys.settrace`; base64 JPEG q75. Viewer mode also suppresses evaluation (`utils/decorators.py:67–72`). mini-mesh never enables it (`--vis tensorboard`). | Replaced by a small live hook per fork (1.6). |
| Trainer outputs | `step-%09d.ckpt` every `steps_per_save`, keeping only the latest by default (`base_config.py:128`); scalars via `writer.put_*` every `steps_per_log`; composite eval images every `steps_per_eval_image` (2500 fast, 5000 default); `GLOBAL_BUFFER` rates and ETA. | The live hook adds one `Writer` that handles every event type. |

---

## 1. Architecture

### 1.1 Processes and ownership

```
browser (TS app; three.js WebGPURenderer w/ WebGL2 fallback; Spark on its own WebGLRenderer)
  │ HTTP (commands, uploads, artifacts)   SSE (durable events, log deltas)   WS /live (binary frames + cameras)
  ▼
web service  (Python, host, no torch; Starlette + uvicorn)        restartable; owns no pipeline state
  │ private records (1.7)           reads journal.jsonl / log.txt (tail)      live.sock per run (relay)
  ▼
run supervisor  (Python, host, one per attempt, detached: setsid, survives web restarts)
  ├── spawns scripts/run.sh | docker/run.sh   (argv, no shell; stdout+stderr → log.txt directly)
  ├── sequencer: ingests producers/*.jsonl → journal.jsonl (sole writer, explicit seq)
  ├── cancellation: processes and Docker container by a random token, verified stop
  └── records the outcome, which frees the GPU
pipeline producers (run.sh, stage scripts, live hook): each writes its own producer journal
training live hook (sdfstudio / nerfstudio fork): live.sock (Unix socket, private dir), durable records → producer journal
native renderer (P4, optional, C++): started by the web service on demand; WebRTC media direct to browser
```

- **Web service**: one Python process on the host, as `webui.py` was. Dependencies: `starlette` (BSD-3),
  `uvicorn` (BSD-3), `pydantic` v2 (MIT), `watchfiles` (MIT; notifications are wake-ups only, never proof of
  completeness), `numpy`, `pillow` (frame thumbnails; already an optional core dependency, pinned for issue #52). It
  can be killed and restarted at any time: it rediscovers attempts from the private records and from their directories,
  and reads their journals.
- **Run supervisor** (`python -m mini_mesh_viewer.supervise <run> <attempt>`): started detached (`setsid`, stdio to
  files) by the web service. It owns the pipeline process, writes its stdout/stderr straight into `log.txt` (so the
  pipeline does not die of SIGPIPE if the supervisor dies), records the exit status, performs cancellation, and is the
  one writer of `journal.jsonl`. It exits after the pipeline ends and the
  journal is drained. A stop request is the file `<n>.stop` in the state directory, which the supervisor polls and
  which therefore survives its death. The supervisor holds `<n>.lock`; when the web service can take that lock while
  the attempt is unfinished, the supervisor is dead and a new one adopts the attempt: it finds the pipeline by the
  record's token in the environment and by the recorded PID and start time, the container by the same token in its
  label, continues each producer after the last `pseq` in the journal, and takes the outcome from `run.sh`'s own exit
  record.
- **State directory** (`registry.py`): `$XDG_STATE_HOME/mini-mesh`, mode 0700, outside every dataset. It holds the
  authoritative record of each attempt started here, written atomically when the attempt is created: run and attempt,
  dataset, argv, spec, roots, repository, scene to score on, the token, and later the PID, the outcome and what the
  training wrote. Supervising, adopting, stopping, resuming and cleaning up read these records and nothing from the
  dataset (1.7).
- **Pipeline producers**: `scripts/run.sh` and everything below it, unchanged in contract. When `MINI_MESH_ATTEMPT_DIR`
  is set they append records to their own producer journal; when it is unset they behave as now, so CLI use,
  `batch.sh` and `scene.sh` are unaffected.
- **Training live hook**: fork-side, off by default (`--live.enabled True`), serves `live.sock` (1.6).
- **Native renderer** (P4): separate C++ process, section 2.3.
- **One run at a time**: a run is admitted under `launch.lock` in the state directory, and only when every recorded
  attempt has an outcome. An attempt gets its outcome once its processes and its container are confirmed gone, so the
  death of a web service, a supervisor or a Docker client frees nothing. A second web service or a restarted one reads
  the same records. A record that cannot be read blocks admission with a message that names the file, since its run may
  still use the GPU. Runs from the command line are not seen.
- **Failed writes**: if the supervisor cannot write the private record after the pipeline has started, for example on a
  full disk, it goes on supervising and tries again. The outcome goes into the private record first and then into the
  journal, and the record notes that too. If the supervisor dies in between, the next one completes the journal, so a
  connected browser still sees the end.

### 1.2 Runs, attempts, on-disk layout

A **run** is one reconstruction the user started (one RunSpec). An **attempt** is one invocation of `run.sh` for it.
Resume creates a new attempt of the same run with `parent_attempt` and `resumed_from_step`; a new configuration is a
new run. IDs: `run_id = <UTC yyyymmddThhmmssZ>-<8 hex from os.urandom>`, and the directory appears under its name only once it is complete; attempts
are `1, 2, …`. Each attempt has its own sequence namespace.

```
<dataset_root>/.mini-mesh/runs/<run_id>/
  run.json                  RunSpec as submitted, immutable
  attempts/<n>/
    attempt.json            argv as executed, mode, versions (mini-mesh, forks, COLMAP), parent/resume info; for display
    journal.jsonl           committed events, explicit seq, single writer (supervisor)
    producers/<name>.<pid>.jsonl   one file per producer process, one writer each
    log.txt                 merged stdout/stderr
    stop                    tells the scripts that they were stopped and did not fail
    artifacts/              immutable copies: previews, thumbnails, prep data, sharpness, metrics, SfM snapshots,
                            mesh/splat snapshots, eval images
```

```
$XDG_STATE_HOME/mini-mesh/          (~/.local/state/mini-mesh)
  launch.lock               held while a run is admitted
  runs/<run_id>/<n>.json    the authoritative record of the attempt
  runs/<run_id>/<n>.lock    held by the attempt's supervisor
  runs/<run_id>/<n>.stop    exists once a stop was requested
  runs/<run_id>/<n>.cid     Docker container ID (docker mode)
  runs/<run_id>/<n>.log     what the supervisor prints
```

`dataset_root` is the directory `run.sh` writes into: `dirname "$input_path"` for both file and directory inputs
(`run.sh:305–307`). The web service validates that this directory, not just the selected input, lies inside a
configured `--root` (realpath, no symlink escape; `paths.py` holds the one check). Discovery scans
`--root` for `.mini-mesh/runs/*/run.json`, including roots that are datasets themselves; nested roots are deduplicated by realpath. The scan skips
stage outputs (`images*`, `masks*`, `sparse*`, `train`), so runs started here and their datasets are listed from the
records, whatever the dataset is called. A finished run directory that holds a symlink where a run writes none is not listed.

**Imported runs.** A run directory without a record, or in another place than its record says, was imported: copied
from another machine, moved, or shipped with a dataset. It is shown read-only. It is never supervised, stopped or
resumed, and without an outcome its status is `unfinished`. A copy is not listed while the original is.

**Dataset mode.** Datasets processed from the CLI (no run directory) open read-only. The web service infers which
artifacts are **available** (frames, SfM model, `transforms.json`, prep data, experiment configs and checkpoints,
exported files), never that a stage succeeded; completion is "unknown" where the evidence is insufficient (for
example a training directory without a final checkpoint, which `run.sh:149–162,797–813` also treats specially).

### 1.3 Producers, records and the sequencer

Producers write **complete records** to their own file; the supervisor alone sequences them. This avoids the false
assumption that concurrent `O_APPEND` writes of arbitrary size to a regular file stay whole (`PIPE_BUF` covers pipes
and FIFOs, [pipe(7)](https://man7.org/linux/man-pages/man7/pipe.7.html); [open(2)](https://man7.org/linux/man-pages/man2/open.2.html)).

- **Emitters**, stdlib only, so they run in every environment the pipeline uses (host venv, Docker image, IDArb venv):
  - `scripts/events.py`: `emit(type, **data)`; serialises with `json.dumps`, writes the line with one `os.write` to
    `producers/<name>.<pid>.jsonl`. Also a CLI (`python scripts/events.py <type> key=value …`) for shell callers, so
    bash never hand-escapes JSON.
  - `scripts/events.sh`: `emit` wraps the CLI; a no-op without `MINI_MESH_ATTEMPT_DIR`; always `|| true`, so an
    emitter failure never aborts a stage under `set -e`.
- **Producer record**: `{"pv":1, "producer":"run.sh", "pseq":17, "t":<unix ms>, "type":…, "data":{…}}`. `pseq` is
  per-producer and monotonic.
- **Sequencer** (in the supervisor): tails every producer file (inotify wake-ups plus a 250 ms poll), takes only
  newline-terminated lines, validates them against the producer schema, and appends the accepted event to
  `journal.jsonl` with the next explicit `seq`. A malformed line becomes a `producer.error` event; it does not stop the
  run. Ordering: within a producer by `pseq`; across producers by ingest order, with one rule that keeps stages
  causal: before committing a `stage` record from `run.sh`, the sequencer drains every other producer file (child
  processes of that stage have exited by then, because `run.sh` waits for them).
- **Recovery**: on start or adopt, the reader of `journal.jsonl` accepts lines up to the last valid newline-terminated
  record; an interrupted final record is truncated away (the supervisor) or ignored (readers). Clients reduce events
  idempotently by `(run, attempt, seq)`. The guarantee: no committed event is lost and no event has its effect twice;
  network delivery itself is at-least-once.

**Stage instrumentation.** `stage_run`/`stage_skip`/`output_skip` describe starts and skips only, and `finish_script`
also fires on early validation failures (`run.sh:17–34,55–70`). So `run.sh` emits `stage{state:"done"}` explicitly
after each stage's command succeeds, `stage{state:"failed"}` from the trap with the stage that was running (or
`stage:null` for validation failures), and avoids the duplicated video skip (`run.sh:619–629`). Cancellation is
recorded by the supervisor (`attempt{state:"cancelled"}`), not inferred from a failing exit code.

| Stage | Event (`type`) | Payload | Producer and notes |
|---|---|---|---|
| all | `stage` | `stage` ∈ video,sfm,process,train,export,score; `state` ∈ running,skipped,done,failed; `reason` | `run.sh` (above). |
| all | `progress` | `stage`, `task`, `done`, `total?`, `unit` | Throttled to ≤4 Hz by the emitter. Parsed log progress (COLMAP) is advisory, never authoritative. |
| all | `artifact` | registration (1.4) | Any file a view can show. |
| all | `attempt` | `state` ∈ started,succeeded,failed,cancelled; `exit_code` | Supervisor. |
| video | `video.probe` | duration, fps, size, frame count (nullable) | `ffmpeg.sh` probes unconditionally under `MINI_MESH_ATTEMPT_DIR` (today it probes duration only in some branches, `ffmpeg.sh:148–156`). |
| video | `artifact` role=`frames` | batch of completed frames | FFmpeg's image2 muxer publishes each image atomically by rename ([img2enc.c](https://github.com/FFmpeg/FFmpeg/blob/master/libavformat/img2enc.c#L386)); `ffmpeg.sh` reports the batch of new complete files once a second. Thumbnails are made lazily by the web service. |
| video | `artifact` role=`sharpness` | per-frame scores, window bounds, picks | `sharp_frames.py --scores <file>`; its stdout (the picked indices consumed at `ffmpeg.sh:210`) stays unchanged. |
| sfm | `artifact` role=`sfm_model`, revision n | COLMAP binary model | COLMAP's incremental mapper writes snapshots with `--Mapper.snapshot_path` every `--Mapper.snapshot_frames_freq` registered frames; the Docker build's COLMAP has the option ([option_manager.cc at c5f9cefc](https://github.com/colmap/colmap/blob/c5f9cefc/src/colmap/controllers/option_manager.cc#L613-L615)). The mapper creates the directory before writing ([incremental_pipeline.cc](https://github.com/colmap/colmap/blob/c5f9cefc/src/colmap/controllers/incremental_pipeline.cc#L62-L75)), so a watcher in `sfm.sh` publishes a snapshot only once all three files parse, copying it into `artifacts/sfm/<n>/`. The option is probed in the execution environment (inside the container in Docker mode). Each revision **replaces** poses and points: bundle adjustment moves existing cameras and points (`sfm.sh:292–305`). GLOMAP and HLoc/VGGSfM publish the final model only. |
| sfm | `artifact` role=`sfm_model` final | after canonicalisation, BA and `--undistort` | `sfm.sh`, `undistort.sh`. Read on the host by one numpy COLMAP reader, extracted from `clean_mesh.py:191–206` into a shared module and extended with cameras/images. |
| process | `progress` task=`sam3.track` | pass (forward/reverse), frame k/N | `sam3_masks.py`: it tracks both passes before writing any mask (`sam3_masks.py:133–174`), so progress comes from the tracker loop. |
| process | `artifact` role=`masks` | batch of finished mask files | `sam3_masks.py` after writing; for `rembg` from its per-file output. |
| process | `artifact` role=`object_bound` | centre, radius, box | `object_bound.py`. |
| process | `artifact` role=`prep` | manifest (summary, warnings, frames worst-first with flags, thresholds, bound) + binary arrays (points, colours, voxels, frusta) + thumbnails as separate files | `prep_viewer.py --out-dir`; same `build()` data, split so a live view does not reload one large JSON. |
| train | `train.config` | model, preset, steps, channels offered, frame edge `data→train` | Live hook at trainer setup. |
| train | `scalars` | `step`, `{name: value}` | Live hook, decimated to ≤2 Hz into the producer journal. |
| train | `artifact` role=`eval_image` | the composite eval images as the fork produces them | `LiveWriter.write_image`. |
| train | `checkpoint` | step, path, still_present | After `save_checkpoint`; the hook marks older ones gone when the trainer deletes them. |
| train | `artifact` role=`mesh_snapshot` / `splat_snapshot` | PLY, step | Opt-in, 2.2. |
| export | `artifact` | every output: `mesh.ply`, OBJ + MTL + textures, `mesh.glb`, `mesh.clean.glb`, `*.idarb.glb`, `*.web.glb`, TSDF/Poisson PLY, point clouds, `splat.ply`, `splat.clean.ply`, `.sog`, orbit frames, `mesh_frame.json` | `export.sh` and its Python steps (`export.sh:88–109,124–144,671–721,742–790`); a run may legitimately end without a GLB. |
| score | `artifact` role=`scores` | metrics + alignment, bound to a benchmark scene | 1.8. |

### 1.4 Artifacts: registration, identity, serving

Every `artifact` event registers `{id, rev, role, attempt, frame, resources:[{name, relpath, size, identity}], meta}`.
`identity` is `sha256` for files ≤256 MB and `(dev, inode, size, mtime_ns)` above that. Resources list every file the
artifact needs (a glTF's buffers and images, an OBJ's MTL and textures), validated at registration: a glTF that
references a URI outside its own resource list is registered as broken.

- **Serving**: `GET /artifacts/<id>/<rev>/<name>` only, with range requests and `ETag` = identity; there is no path
  route. The handler re-checks identity before serving; a mismatch returns `410 Gone` and appends
  `artifact.superseded{id, rev}`.
- **Immutability**: small things are copied into `artifacts/` at registration (previews, thumbnails, prep data,
  sharpness, metrics, SfM and training snapshots, eval images). Large outputs (meshes, splats, textures) are
  reflinked into `artifacts/` when the filesystem supports it (`FICLONE`); otherwise they stay in place and become
  superseded when the pipeline rewrites them (`run.sh:635–638` removes frames on rerun, `undistort.sh:72–75` moves
  frames and models, `run.sh:724–750` moves `images/`, `run.sh:792,814–816` reuses and deletes experiment
  directories). The UI shows superseded artifacts as unavailable; it never serves newer bytes under an old identity.
- GT meshes are registered by the score step like any other artifact.

### 1.5 Wire protocol

**One schema.** `viewer/backend/mini_mesh_viewer/protocol.py` (pydantic v2) defines three families: producer records,
committed events, and live messages. `make protocol` writes `viewer/protocol/schema.json` and
`viewer/web/src/protocol.gen.ts` (via `json-schema-to-typescript`). `make check` regenerates into a temporary
directory and diffs, so it stays non-mutating. The emitters and the fork hooks do not import pydantic; recorded
fixtures from them are validated against `schema.json` in mini-mesh's tests.

**Versioning.** Producer records carry `pv`, committed events and live messages `v`. Additive changes (new optional
fields, new event types) keep the version; readers ignore unknown fields and unknown event types. Unknown **commands**
return `400 unknown_command`. A major bump changes the version; the web service keeps readers for every major it has
shipped, so old run directories stay readable, and rejects live peers with another major
(`{"error":"protocol_version","expected":…,"got":…}`).

**Transports.**

1. **HTTP (JSON)** for commands, uploads, artifacts, snapshots of state:

   | Request | Effect |
   |---|---|
   | `GET /api/session` | Exchanges the start-up token for the session cookie (1.7). |
   | `GET /api/presets` | Preset and override catalogue from `run.sh --list-presets --json` (#53). |
   | `GET /api/runs`, `GET /api/runs/{run}` | Run index; one run with attempts and a state snapshot at watermark `seq`. |
   | `POST /api/runs` | RunSpec → validate → new run, attempt 1, supervisor started; `409 busy` while an attempt has no outcome. |
   | `POST /api/runs/{run}/stop` | Body `{"attempt": n}`, the attempt that was shown; `409 stale` if a later one followed. Returns once termination is verified, or `504 stopping` while it is not (1.7). |
   | `POST /api/runs/{run}/resume` | New attempt (1.7). |
   | `POST /api/uploads` (chunked, size-capped) | Video upload into a new dataset directory under a root. |
   | `GET /api/browse?root=&path=` | Directory listing inside roots for the input picker. |
   | `GET /api/gallery` | Every capture with its runs and the results no run record tells about (below). |
   | `GET /api/runs/{run}/settings`, `GET /api/results/{id}/settings` | The settings as catalogue flags, with the preset's values. |
   | `GET /api/settings/diff?a=&b=` | The settings of two results that differ, and what either side does not record. |
   | `GET`, `PUT /api/results/{id}/picture` | The strip of square views a browser rendered of a result. |
   | `GET /api/datasets/{id}/photo` | One input photo, scaled down. |
   | `POST /api/datasets/{id}/remove` | Moves the scan's folder to `.removed` in its root (below). |
   | `POST /api/removals/{removal}/undo` | Moves it back. |
   | `POST /api/exports` | One-file export (section 3); returns an artifact. |
   | `GET`, `POST /api/photo`; `GET /api/photo/{root}/{name}`, `POST …/draw`, `…/review`, `…/order` | The one-photo page: runs `scripts/create.py` in a folder of a root, in the background. Both paid steps take the price the page showed, which `create.py` refuses to exceed. |
   | `GET /artifacts/<id>/<rev>/<name>` | 1.4. |
   | `POST /api/native/…` | P4 start/stop/signaling. |

**Gallery.** It reads the files runs write; there is no database, and what it keeps in memory (each attempt's
journal without scalars, until the journal changes) only saves reading again. A result without a run record has
only what its trainer's `config.yml` states (method, steps, checkpoint interval), marked `partial`, or nothing,
marked `unknown`. A project of `create.py` is listed once it has a finished model, each `models/*/*.generated.json` as
a card with `route: "created"` and the generator in place of the preset. A picture is named after the size and time
of the result file it shows, so a rewritten result has none. It is stored in the run's directory, or in the user's
cache for a result without a record; a run that was started elsewhere takes none. `viewer/fixture/make_gallery.py`
writes a root to develop against.

The library has one card per capture, with the result that stands for all (`bestOf` in `state/scans.ts`: the running
one, then the newest finished scan, then a generated model) and a button for the others. A `create.py` project that
names its scan (`scan` in `create.json`) has no card of its own. The open result offers one version per form (mesh,
splats, NeRF, generated); the camera stays where it is if both know a frame of the scan. The names and icons of the
forms are in `ui/forms.ts`, which the project page uses too.

**Removing a scan.** The gallery page moves a scan's folder to `<root>/.removed/<name>`, with a number if the name is
taken, by one rename. Nothing is copied or deleted, and there is no move to another file system: if the rename fails,
the page says why. Nothing under `.removed` is listed, browsed, run or served. There is no trash page: the page offers
Undo while it is open, and the folder can always be moved back by hand. The service remembers its removals until it
stops, and the browser names one by its id, never by a path. Undo is refused when anything is at the old place.
A removal is refused:

- for a root itself, or a scan with another root in it;
- for a scan that holds another scan or lies inside one;
- while a run uses the scan, as its dataset or as the scene to score on, until its supervisor has written the end;
- while an export or the data preview is being made from it;
- while `create.py` holds a project's `.lock` to order something.

Starts and removals share the launch lock, and a start looks for its input again under it. Only this app's runs,
exports and previews are known: a `run.sh` or `mini-mesh-viewer export` started from a shell is not.

2. **SSE** `GET /api/runs/{run}/events?attempt=&since=<seq>`: committed events after the watermark, then live; each SSE
   message carries `id: <attempt>:<seq>`, so the browser's `Last-Event-ID` resumes reconnects. Log deltas go on a
   second stream, `/api/runs/{run}/log?attempt=&from=<byte>`, batched at ≤10 Hz. A large backlog never delays a
   command, because commands travel over separate HTTP requests.

3. **Binary WebSocket** `GET /api/runs/{run}/live` for disposable traffic only: camera requests up, surfaces and field
   frames down.
   Frame layout: `u32 LE header_len | header JSON (≤4 KiB, UTF-8) | payload (≤16 MiB)`. Header:
   `{"v":1,"type":"field.frame","step":…,"cam_rev":…,"settings_rev":…,"w":…,"h":…,"color":{"format":"jpeg|webp|png","offset":0,"length":…},"depth":null|{"format":"u16le","compression":"deflate-raw","kind":"z","near":…,"far":…,"invalid":65535,"offset":…,"length":…},"alpha":null|{…}}`.
   Flow control by **credits**: the browser grants one credit after it has decoded and displayed a frame (two at most);
   the web service forwards credits to the hook; the hook sends only with credit. Up: `field.camera` (newest replaces
   any pending one), `field.settings`, `field.move`, `field.budget`, `field.pause` (lease, 2.2), `credit`.
   A trainer whose status has `shapes: true` answers `field.settings{shapes: true}` with `field.shape` messages (the
   surface as a mesh) and with frames that have opacity and all channels. Neither side needs the other to know this: a
   trainer without it ignores the commands, and a browser that does not ask gets JPEGs on black.

   `GET /api/runs/{run}/nerf` takes and sends the same messages for a finished NeRF. `nerf.py` starts
   `scripts/nerf_view.py` for it (in the container if the run used one), which loads the checkpoint into the fork's
   preview. There is one such process per app. It ends 30 s after the browser has left, which it notices itself, and
   within 2 s of the start of any run; while a run goes on, or for a run that this app did not train, the socket
   closes with 4409 and the reason. The browser leaves when the page is hidden or nobody moved the view for five
   minutes.

Envelope of a committed event (SSE `data`, and one line of `journal.jsonl`):

```json
{"v":1,"run":"20261221T140501Z-3fa1c2d9","attempt":2,"seq":412,"t":1766325912345,
 "producer":"run.sh","type":"stage","data":{"stage":"sfm","state":"done"}}
```

### 1.6 Training live hook (both forks)

One module per fork (`sdfstudio/viewer/live.py`, `nerfstudio/viewer/live.py`), a `LiveConfig` section independent of
`--vis`, so TensorBoard logging and evaluation stay as they are. The two forks share the wire contract, not model
code: their models differ in chunking and outputs (sdfstudio `base_model.py:169–196` takes `keys=`; nerfstudio's
pinned [base_model.py](https://github.com/hummat/nerfstudio/blob/55a1f83025bb28cbf792760c9b79f9eb22c3a2e4/nerfstudio/models/base_model.py#L164-L201)
does not), so each has its own adapter.

- **Hook point**: called on the training thread after each iteration (next to `_update_viewer_state`). An I/O thread
  owns the socket and a latest-request mailbox; it never touches model weights.
- **IPC**: Unix socket `live.sock` in a short private directory `$XDG_RUNTIME_DIR/mini-mesh/<run_id>-<attempt>/`
  (mode 0700; short because `sun_path` holds 108 bytes, [unix(7)](https://man7.org/linux/man-pages/man7/unix.7.html)).
  In Docker mode `docker/common.sh` bind-mounts that directory at `/run/mini-mesh`; the container already runs as the
  host user (`-u $(id -u):$(id -g)`), so permissions match. A TCP port would not do: a trainer listening on the
  container's loopback is unreachable through a published port, which forwards to the container's network address
  ([Docker port publishing](https://docs.docker.com/engine/network/port-publishing/)).
- **Durable vs disposable**: scalars, checkpoints, snapshots, eval images and `train.config` go only to the hook's
  producer journal (and thus the sequencer); frames and cameras go only over `live.sock`. No event takes both routes.
- **`LiveWriter(Writer)`** implements every method the dispatch in `utils/writer.py:185–195` can call
  (`write_image`, `write_scalar`, `write_scalar_dict`, `write_config`), so registering it cannot break existing
  scalar or config events.
- **Channels**: canonical names `rgb, depth, normal, accumulation, base_color, roughness, metallic`. Today the PBR field
  calls base colour `diffuse` (`fields/sdf_field.py:745–784`); the adapter maps it, and after #53/fork v0.12.0 every
  appearance (`radiance|reflective|pbr`) exposes `base_color` where it has one. The hook renders only the displayed
  channel plus depth, through `keys=` where the model supports it, since unfiltered outputs include large per-sample
  tensors. Eval images stay the fork's composites.
- **Render hygiene**: `torch.no_grad()` (not `inference_mode`: SDF normals take local gradients,
  `sdf_field.py:961–986`), save and restore `model.training` and the CPU/CUDA RNG states in `finally`. Only rank 0
  serves; the hook disables itself with a message when `world_size > 1`.
- **Depth**: sdfstudio's `depth` output divides expected ray distance by `directions_norm`
  (`base_surface_model.py:530`), i.e. z along the optical axis in training units; the header says `kind:"z"` and the
  units, the client converts to its renderer's depth, background pixels (accumulation below a threshold) are `invalid`.
  A depth buffer is drawn only against the camera revision it was rendered for, and it is sent only while depth-tested
  overlays are visible.
- **Landing**: after fork v0.12.0 (the #53 option rewrite), additive, as v0.12.x; mini-mesh pins it.

### 1.7 Run control and security

**Threat model.** The contents of a dataset are untrusted, however they got there: a dataset may be a download, and a
`.mini-mesh` directory may come with it. So is any web page that the browser has open. Neither may start a command,
signal a process, remove a container, load a checkpoint, or read or write a file outside the configured roots. Another
process of the same user that runs at the same time is not defended against: it could do all of that without the app.
There is therefore no protection against links that are swapped between a check and its use.

What follows for run control:

- Commands, PIDs, container labels and checkpoints are taken from the state directory (1.1), never from the dataset.
- Processes are signalled through a pidfd after the token in their environment, or their session with the recorded PID
  and start time, has been checked. A container is removed only if its label carries the token.
- Files of an attempt are opened without following links, and directories that are links are refused.
- What a producer writes can break what is shown, not the supervisor: a bad offer becomes a `broken` artifact.
- Stopping finds the attempt by its private record, whatever became of the run's directory. An unfinished run stays
  listed in any case.
- Before a start or a resume, the dataset and the scene to score on are searched for links that lead out of the roots.
  One is enough to refuse, because the stages write into these directories and over the files in them.
- Removing a scan renames its folder and does nothing else to it. The folder is one the catalogue lists, named by its
  id. The new name is taken before the rename, so nothing is ever written over, and a `.removed` that is a link is
  refused.
- Loading a `config.yml` or a checkpoint can run code. The private records therefore hold inode, size, modification and
  change time of every such file that a training started here wrote. If the experiment holds any other, a resume is
  refused, and a new run must take another name or overwrite the training. This also covers trainings from the command
  line and checkpoints restored from a backup.

**RunSpec** (designed against #53):

```json
{"input": "warrior/warrior.mp4", "root": "minis", "mode": "local|docker",
 "preset": "object", "steps": 10000, "name": "warrior",
 "overrides": {"video": {"fps": 2}, "sfm": {"undistort": true},
               "process": {"mask": "sam3", "mask_prompt": ["figurine with base"]},
               "export": {"resolution": "1024", "sog": true}},
 "overwrite": [], "benchmark": {"scene": "warrior"}}
```

- **Typed overrides only.** The allowed overrides, their types and ranges come from the same `--list-presets --json`
  output that lists the presets (#53 implements it); `RunSpec → argv` is one pure function that rejects anything else.
  There are no free-form `extra_args` in the web API: an argv array blocks shell injection but not dangerous CLI
  options (`train --preset ./file.sh` sources a shell file). Unrestricted arguments remain a CLI feature.
- **Tooltips**: the same output gives every preset, override and form field a `label` and a `help` text: the effect, when
  to change it, and the cost. The front end adds the default and the flag. A test fails when one lacks its text. Scores
  and view controls have no catalogue entry, so `ui/scores.ts` and the views hold their texts.
- **Names**: `name` must match `^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$`, because `run.sh:792,814–816` builds and removes
  directories from it.
- **One active run**, enforced when a run is admitted (1.1).
- **Stop**: supervisor sends SIGTERM to every process of the attempt; in Docker mode `docker/run.sh` is started with
  `--cidfile` and `--label mini-mesh.run=<run_id>.<attempt>.<token>` (new env passthrough
  `MINI_MESH_DOCKER_CIDFILE`, `MINI_MESH_DOCKER_LABEL`), and the supervisor looks the label up, runs `docker stop -t 10`,
  then `docker rm -f`, kills what remains of the client, and looks the label up again until no container is left ([`--cidfile`](https://docs.docker.com/reference/cli/docker/container/run/#capture-container-id---cidfile)).
  `attempt{state:"cancelled"}` follows verification. While Docker does not answer or the container does not end, the
  state is `cleaning` with the reason, the GPU stays reserved, and the supervisor tries again every second. The one
  case that needs no answer from Docker is a client that ended by itself with status 125 and without a container ID: it
  creates and starts a container in two requests, so it started nothing.
- **Resume**: new attempt from the run's spec with every `overwrite` cleared, skips that `run.sh:535–545` would reject
  removed, and `train --resume[-step]`. The spec is checked against the current roots again, and the checkpoint and the
  experiment's `config.yml` must be the files that this run's own training wrote (see the threat model), also when only
  the export is left. The exports are written again. Resume is offered only for runs the
  app created; it never loads configs or checkpoints from uploaded or foreign datasets.
- **Security, even on loopback** ([OWASP WebSocket cheat sheet](https://cheatsheetseries.owasp.org/cheatsheets/WebSocket_Security_Cheat_Sheet.html#origin-header-validation)):
  bind 127.0.0.1 by default; reject requests whose `Host` is not the bound name; check `Origin` on every state-changing
  request, SSE and WebSocket handshake; the start-up URL carries a random token that `/api/session` trades for an
  `HttpOnly; SameSite=Strict` cookie; state-changing requests also need a CSRF header (double-submit); upload size cap;
  roots are explicit command-line arguments. Remote use goes through SSH port forwarding or a TLS reverse proxy; plain
  HTTP on a LAN address is not a secure context, so WebGPU would not be available there either
  ([Secure Contexts](https://developer.mozilla.org/en-US/docs/Web/Security/Defenses/Secure_Contexts)).

### 1.8 Coordinate frames and cameras

Named frames, with directed transforms published by the producer that creates them:

| Frame | Defined by | Edge (producer) |
|---|---|---|
| `sfm/<rev>` | a COLMAP model revision | none until processing; displayed with a provisional up (mean camera up) |
| `data` | `transforms.json` after `sdf-process-data` | `sfm→data` from the process step, which transforms the point cloud too (`process_data/colmap_utils.py:523–538,744–746`) |
| `train` | the fork's dataparser output | `data→train` exactly as the dataparser reports it (it already composes `applied_transform` and `applied_scale`, `nerfstudio_dataparser.py:329–361`); never re-derived, to avoid applying it twice |
| `mesh` | `mesh_frame.json` | `train→mesh` (`mesh_frame.py`) |
| `gt/<scene>` | the benchmark scene | `mesh→gt` from `benchmark.py score`'s fitted alignment |
| `display` | `data` rotated so its `up` is +Y | `data→display`; benchmark alignment stays separate from this display rotation (`benchmark_viewer.py:143–163,240–248`) |

Edges are `{from, to, matrix (4×4, row-major), scale}`; the client composes the path to `display` and never guesses.
Cameras everywhere (SfM, prep, live requests) carry `fx, fy, cx, cy, width, height`, `distortion {model, params}` or
`undistorted: true`, `crop` (when `process` cropped), `convention` (`opencv`), and `c2w` row-major. `benchmark.py`'s
camera round trip (`:1552–1589`) is the template for the projection tests.

**Scoring binding.** `benchmark.py score` is a separate command (`benchmark.py:1713–1806`), not part of `run.sh`. A
RunSpec may name `benchmark.scene`; after export the supervisor runs `benchmark.py score` for that scene in its own
uv-script environment (Open3D) and registers the scores, alignment and GT mesh. Existing benchmark results can be
imported per scene. Without a GT mesh, image-only metrics (PSNR, LPIPS) are still shown.

### 1.9 Built differently

- **Identity**: in dataset mode always `(dev, inode, size, mtime_ns)`; in runs `sha256` when all files of an artifact
  together are at most 256 MB. A mismatch returns 410 always, but only an unfinished attempt gets the
  `artifact.superseded` event, since the journal of a finished one is closed.
- **Copies**: without reflinks, small files are copied and large ones hard-linked; where neither works the file is
  served in place.
- **Start-up token**: valid until the web service stops, so that a second browser can use it.
- **SSE streams** stay open after the run has ended. New records are found by polling every 0.2 s.
- **Uploads** are one streamed `POST /api/uploads?root=&name=` with a cap of 16 GiB, not chunks.
- **Schemas**: `producer.schema.json` for the emitters and `schema.json` for the rest.
- **Export** picks the best artifact of each kind instead of taking a selection. Preview mode recompresses GLB
  meshes and splat PLYs; other meshes stay as they are. mini-mesh writes no `.gltf`. The training curves and the last evaluation images
  are always in it, `--with-snapshots` adds the earlier ones and the mesh snapshots.
- **Live hook**: in `sdfstudio/engine/live.py`, `live_preview.py` and `live_snapshots.py`, next to the trainer that calls
  it, and in the same places in the nerfstudio fork. `--live.attempt-dir` turns the reports on and `--live.socket` the
  preview; there is no separate switch. A trainer from before the hook shows the log and the exports only.
- **Splat snapshots** (`splat_snapshot`, splatfacto only) hold the visible Gaussians with their base colour, without the
  view-dependent part, which would make up three quarters of the file.
- **Pictures of an SDF training** show the object alone and take 16 samples per ray, placed by the SDF grid of the last
  surface (2.2). `keys=` and the 48-sample drafts are gone from the sdfstudio fork.
- **Budget**: credit that comes in with the training time, holds at most 200 ms and may go into debt, instead of a 10 s
  window. Everything the hook does between two steps is charged to it, the reports too. A render or snapshot that takes
  longer than its credit is made up for before the next one. A paused training is not on the budget.
- **Moving frames** of the nerfstudio fork come at most 15 times per second. What a higher rate would cost goes into
  their size, which follows from the measured time of whole frames, encoding included.
- **The socket's folder** is `/tmp/mini-mesh-<uid>` without `XDG_RUNTIME_DIR`. If the folder is not a directory that only the
  user can access, the run goes on without a preview and its log says so.
- **Errors in a preview** switch the preview off for the attempt and show the reason. They do not stop the training,
  which may have run for hours.
- **Mesh snapshots** evaluate the whole grid between two steps, so all of it shows the same weights. A process of its own
  does the marching cubes, because on a thread they would hold up the training's Python code. A snapshot that is due
  while the one before it is not finished is skipped.
- **Refined stills** of the nerfstudio fork go to full size in steps and then add 15 jittered passes to the first; their
  depth is that of the first pass.
- **Train view**: asks for a picture once the view has rested for 300 ms (80 ms where there is no surface to look at) and
  leaves the training's time alone while it moves; until then it shows the last surface, or the SfM points and the last
  mesh with trainers that send none. It closes the socket when the page or the field is out
  of sight. With a trainer that sends no surface it also closes after a minute without movement (five while the training
  is held). It draws the field on top of the
  scene and asks for no depth, so nothing hides behind it. Splat snapshots have a view of their own next to it. One
  browser window at a time has the preview; the newest takes it over.
- **After a restart of the web service** an open page says that it needs the new address, and goes on when that has been
  opened in any tab of the browser. The training is not affected.
- **Train view, picture** of a trainer without surfaces: it covers the whole window, as every other scene does. Its camera has the centre of the image
  in the middle of the part that no panel covers. A picture of about one colour, as before the model has a shape, is not
  shown; the points stay. The window has the colour of the picture's corners while it is on show, and between pictures
  only when they follow within half a second. Nothing that comes and goes with a picture may change the layout:
  the view would count as moved and be asked for again.
- **`benchmark_viewer.py`** writes no links; `files.json` says where each file of the manifest is.

---

## 2. Rendering

### 2.1 Client

**Renderer facts.** three.js `WebGPURenderer` falls back to a WebGL2 backend ([docs](https://threejs.org/docs/pages/WebGPURenderer.html));
r188 imports that backend statically, and the on-demand loading PR is still open
([PR #34334](https://github.com/mrdoob/three.js/pull/34334), [r188 source](https://github.com/mrdoob/three.js/blob/r188/src/renderers/webgpu/WebGPURenderer.js#L1-L5)).
Spark 2.4 (MIT) needs a real `WebGLRenderer` ([SparkRenderer docs](https://sparkjs.dev/docs/spark-renderer/);
[spark#394](https://github.com/sparkjsdev/spark/issues/394), open). The browser path tracer is
WebGPU only ([three-gpu-pathtracer README](https://github.com/gkjohnson/three-gpu-pathtracer/blob/main/README.md),
"not yet stable").

**Two viewport kinds, one scene description.**

- **Main viewport** (`WebGPURenderer`): meshes, point clouds, frusta, hull voxels, field layer, mesh snapshots. The path
  tracer draws on its own canvas and GPU device, so the main viewport stays responsive and closing the picture frees
  its memory.
- **Splat viewport** (`WebGLRenderer` + Spark): splats with the same overlays. The views share geometry *descriptions*
  (typed arrays, transforms, styles); each renderer builds its own GPU objects.
- `SplatLayer` interface (load, camera, dispose, pick) so Radix or a Spark WebGPU backend can replace Spark later.
- **Points and voxels** as instanced sprites/quads with a size attribute: `WebGPURenderer` draws point primitives at one
  pixel on both backends ([PointsNodeMaterial](https://threejs.org/docs/pages/PointsNodeMaterial.html)).
- **Benchmark channels** ported to TSL node materials, since `ShaderMaterial` does not run on `WebGPURenderer`
  ([ShaderMaterial](https://threejs.org/docs/pages/ShaderMaterial.html)). Metal and roughness shown as raw linear
  values, normal maps decoded, sidedness kept, and baked-radiance meshes labelled as such (no relighting implied).

**Capability ladder, per feature.** At start the client initialises the main renderer and records which backend it
actually got, then probes a WebGL2 context for Spark, `timestamp-query`, and texture formats. Each feature has its own
row in the status panel:

| Feature | Needs | Without it |
|---|---|---|
| Meshes, points, frusta, field layer, compare | WebGPU or WebGL2 backend | n/a |
| Splats | a WebGL2 context | message in the splat pane |
| Path tracer, OIDN | WebGPU (+ shader-f16 for OIDN speed, unverified) | button disabled with the reason; native mode if available |
| GPU frame timing | `timestamp-query` ([GPUTimer returns null without it](https://threejs.org/docs/pages/GPUTimer.html)) | rolling CPU frame-time estimate |

WebGPU on Linux: Chrome ships it by default on Intel Gen12+ (144) and NVIDIA with driver ≥535.183.01 on Wayland
(147); NVIDIA on X11 and AMD need flags; Firefox on Linux only in Nightly
([gpuweb implementation status](https://github.com/gpuweb/gpuweb/wiki/Implementation-Status)). The reference machine
(RTX 4070, driver 620.85.02, Wayland) is in the supported set.

**MSAA at native resolution, no temporal upscaler.** The plan was `@pmndrs/upscaler` (FSR 2/3-style temporal path) for
both anti-aliasing and speed. Measured with 0.6.2 on the reference machine, it helps with neither:

- *Speed.* Native resolution already holds 60 fps. During a drag at 2560×1440, a 12.9M-triangle mesh takes 2 to 6 ms
  per frame. At 3840×2160 a 50k-triangle GLB takes 3.3 ms (median), a benchmark comparison of four panes 2.1 ms, and
  four panes with 37M triangles between them 9.8 ms, with 16.8 ms between frames at the 95th percentile, all while
  another job kept the GPU about 90% busy. In a test scene at 3840×2160, a frame takes 4.3 ms with MSAA, 9.4 ms with
  the upscaler at native resolution and 6.8 ms from 67%.
- *Quality.* PSNR in dB at 900×600 against 64 samples per pixel, after 64 still frames and, in brackets, while the
  camera orbits by 1° per frame:

  | Scene | MSAA ×4 | three's `TRAANode` | upscaler, native | upscaler, from 67% |
  |---|---|---|---|---|
  | wires, fine print and a checkerboard | 30.2 (30.1) | 23.8 (19.7) | 26.6 (19.1) | 21.2 (17.5) |
  | reconstructed toy, GLB | 49.5 (49.4) | 49.8 (43.7) | 46.9 (42.6) | 45.5 (39.8) |
  | reconstructed goblets, GLB | 40.5 (40.7) | 40.6 (35.7) | 37.3 (33.6) | 35.0 (31.2) |

  In motion the temporal methods smear thin wires and break up edges in front of a bright ground; a still view keeps
  shimmering slightly, where MSAA is constant. The best still view gains 0.3 dB, which is not visible.

FSR sharpening of stills went with it. Look at this again if a later view is too slow at native resolution.

**Render on invalidation.** Frames are drawn only when the camera, scene or a loader changes; Spark's `onDirty` drives the splat pane ([on-demand rendering](https://sparkjs.dev/docs/on-demand-rendering/)).
Adaptive device-pixel ratio, a texture memory budget, at most four concurrent downloads, cancellation of stale
downloads when a newer revision arrives, virtualised thumbnail grids, explicit `dispose()`.

**The window.** A large view in the middle, with panels around it that fold away. There is no framework: a page hands
its parts to one shell (`shell.ts`), which places them.

- *Top*: the scan and what can be done with it, the steps of the pipeline with how each stands (Photos, Cameras,
  Mask, Shape, Model, Compare), and one main action at the right end: export, back to live, go on, try again.
- *Left*: all scans, as pictures or with their names.
- *Middle*: the tools of the step, then the view. During a run it follows the newest state and says what is being
  computed. A step that has nothing to show yet leaves the last picture in place, so the view is never empty. The
  camera stays where it is from step to step; `carried` in `views/view.ts` moves it only when the scene is placed
  elsewhere. Clicking the running step, Esc or "Back to live" follows the run again.
- *Below*: the photos with what is known about each, or the training as a line through its steps.
- *Right*: details in sections that fold: the step, the photo, curves, light, files, settings.
- *Bottom*: the state of the run, its progress and the log.
- `H` hides everything but the view. What is folded or hidden is remembered.
- Below 1180 px the left panel lies over the view when opened, below 1000 px the details do too, and on a phone they
  come up as sheets.
- Colours are CSS variables for a light and a dark theme, which follow the system until chosen. The greys are neutral,
  because a tinted ground changes how the colours of a model look. Blue marks what is chosen and the one main action.
  The font (Inter) and the icons (Lucide) are bundled with their licences.
- The ground under a model shows nothing but its shadows, which are drawn over several frames (`render/shadow.ts`).
- `Ctrl+K` searches the actions and settings of the open page.

**Pages besides the workspace:**

- **All scans** (`#/`; the start page is the running or newest scan): every result and capture found below the roots, grouped by capture, as cards or a table,
  with search and filters. Running jobs show their progress. The details of a result say what differs from its preset,
  give the command, and say so where settings were never recorded. The first time a finished result is listed, the browser
  renders 12 views around it, from the side of the first photo on, and stores them as one image strip (`PUT /api/results/{id}/picture`); until then, and for
  results that this machine did not make, the card shows a photo of the capture.
- **New scan**: an input, then what to make of it (an object, a place, a quick look), which picks a preset. Every setting
  of the preset is in one searchable list; the ones that differ are marked and can be reset, and the exact command is
  always in sight. `#/new/<run>` fills in the settings of an earlier run under a new name.
- **Two results** (`#/compare/<result>/<result>`): both under one camera, meshes and splats alike, with only the settings
  that differ and how many could not be compared; side by side, or one over the other with an edge to drag. When it is not known how the two lie to each other, both are shown at
  the same size and the page says so.

**Views** (all work live and on finished runs or datasets; linked frame selection across Capture, SfM, Prep and Train;
the app follows the active stage until the user opens an earlier one):

- **Capture**: frame strip as `frames` batches arrive, sharpness curve with windows and picks (uPlot, MIT).
- **SfM**: points and frusta per `sfm_model` revision, replacing the previous one; registered/total counts.
- **Prep** (parity with `prep.html`): hull voxels, box, sphere, frusta coloured by worst flag, the photos to check
  worst-first, mask and hull outline, look through a camera, warnings; SAM tracking progress while masks are pending.
- **Train**: scalar charts, eval images with a step slider, field layer (2.2) over a local proxy (SfM points, hull or
  latest snapshot), mesh/splat snapshots when enabled, each picture's step, size, render time and latency.
- **Result**: every export artifact (GLB with Meshopt or Draco geometry, OBJ, PLY meshes, point clouds, splats), channels 1–8, IBL from the Poly Haven
  HDRIs or `RoomEnvironment`, sizes and maps present.
- **Compare** (parity with `benchmark_viewer`): GT and runs in panes, shared camera, alignment and scores from the
  `scores` artifact. GT error channel (key 9): unsigned prediction-to-GT surface distance in scene units, computed per
  vertex by `benchmark_viewer.py` with `benchmark.py`'s `surface_distance()` and stored next to the manifest as float32,
  ordered by node, primitive and vertex of the glTF. The colour scale is shared by all panes; by default it ends at
  the distance three in four vertices stay below, rounded up. Meshes with packed or quantised positions have none. It
  is labelled as a diagnostic: the scored numbers come from area-weighted surface samples (`:975–1000`), not vertices.
- **Render** (in the Result view of the running app): `WebGPUPathTracer` still of the current view, BVH built in a worker, sample budget, stop,
  OIDN denoise (`oidn-webgpu`, MIT code, Apache-2.0 OIDN weights, bundled with a pinned weight set and documented colour
  space; [API](https://github.com/gkjohnson/three-gpu-pathtracer/blob/main/src/webgpu/API.md)), PNG at a chosen size
  and spp. On the reference machine a 50k-triangle mesh at 972×789 takes 3 s with 64 spp and 4 s with 256; 3840×2160
  with 64 spp takes 7 s and 1.3 GB of GPU memory; a 12.9M-triangle mesh takes 27 s, 21 of them for the BVH.

### 2.2 Server-streamed live neural field

**Budget.** The hook keeps a rolling 10 s window of wall-clock time spent in training steps and in live work (renders,
snapshots, GPU-to-CPU copies, encoding). Live work may start only while
`live / (train + live) ≤ 1 − train_share` (default `train_share` 0.9) plus a 200 ms burst allowance. Within the credit
it picks the resolution from its own measured preview rays/s, the sdfstudio/nerfstudio square-root law
(sdfstudio `viewer_utils.py:558–609`; nerfstudio
[`render_state_machine.py`](https://github.com/nerfstudio-project/nerfstudio/blob/main/nerfstudio/viewer/render_state_machine.py);
instant-ngp's `factor = sqrt(pixel_ratio / render_ms * 1000 / target_fps)`, `testbed.cu` ~3316 in
[instant-ngp](https://github.com/NVlabs/instant-ngp)). If the minimum useful height (120 px) does not fit, it lowers
the cadence instead. Snapshots draw from the same budget.

**SDF trainings** (sdfstudio fork, `live_shape.py`, `live_picture.py`, `live_preview.py`). The browser always holds the
last coarse surface and turns it by itself, so a moving view costs the training nothing. Once the view rests, the
trainer's own pictures take its place.

- *Surface.* The SDF on a grid of 128 cells along the longest side of the object's box, surface nets on the GPU, then
  one query of the field per vertex: it gives the colours of all channels and moves the vertex onto the zero level. Each
  vertex carries its place on the surface before, so the browser moves from one to the next in 0.7 s.
- *Picture.* The same grid tells which rays can meet the object and where. Only these are rendered, with 16 samples that
  lie where the grid has its opacity; the field and the way its samples are weighed are the model's own. NeuS takes the
  SDF along a sample for a straight line, so no sample is longer than a cell: beside the silhouette longer ones become
  solid.
- *Frozen weights.* Surface and pictures use a copy of the field's weights that is made with each surface. A picture
  can therefore take several training steps without mixing their weights, and it matches the surface below it.
- *At rest* the picture comes in up to three sizes, each four times the pixels of the last, and starts with the largest
  that takes about 0.03 s to shade. After that it is refreshed whenever a new surface is made: not more than once a second, every
  3 s once the surface hardly moves, and less often if the budget asks for it. Each refresh looks through other points of
  the pixels and is blended with the last ones (weight 1/8 at least), unless the surface moved by more than half a pixel.
- *Channels.* Every frame has all of them: WebP with opacity for colour, normals, base colour and material, and 16 bit
  depth. The browser changes between them without asking, for the surface too, and can light the materials itself.
- *Budget.* The share of the time is the client's to choose (3 %, the run's own 10 %, 40 %). A view that waits for its
  first full picture may run up a debt of 1 s, which is paid back before anything else is made. Rendering stops between
  pieces of 0.02 s, so a view that moves is noticed at once and training goes on in between.
- *The training itself* sees none of it: the random state and the weights are as before, and a run that is watched gives
  the same weights as one that is not (`test_watching_changes_nothing_in_the_training`).

Left out: keeping rendered pixels on the surface after the view has moved. A new view is sharp within about a second,
so there is little to bridge, and the old pixels would carry the shine of another view. This was not tried.

**Splat trainings** still send pictures alone, up to 11 per second, which leaves the points of the capture while the
view moves. The plan is to send the Gaussians themselves, as the surface is sent here:

- 16 bytes for each Gaussian (place, size, turn, base colour, opacity), packed on the GPU. On an RTX 4070 packing and
  copying 100,000 take 2 ms (1.6 MB), 300,000 take 6 ms (4.8 MB) and a million 8 ms (16 MB, the limit of a message).
- One snapshot every second or two then costs a splat training less than 1 % of its time. Over a slow connection the
  size decides the interval, not the trainer.
- The browser draws them with the splat renderer it has for snapshots (Spark takes arrays packed this way), so it needs
  no file in between. Gaussians that come and go have no partner in the last snapshot, so it changes at once.
- The view-dependent colour stays out, at three quarters of the size. At rest the trainer's picture brings it, as now.
- How long the browser takes to load and sort a snapshot has not been measured. That decides whether one a second is
  smooth.

**Rendering rules** where the trainer sends pictures alone (splats, and trainers from before the surface).

- At most one pending camera (newest wins) and one unacknowledged frame (credits, 1.5). The hook checks the camera
  revision between ray chunks and before sending; the client checks it again after decoding and drops stale frames.
- During training every frame is a single pass at the current weights, tagged with `step`. There is no accumulation
  across steps: weights change every iteration.
- **Refinement** (higher resolution, jittered passes accumulated in the hook) happens only on a frozen model: while an
  explicit **pause lease** is held (`field.pause{ttl_s:30}`, renewed by the client every 10 s; disconnect, timeout or a
  lost controller resumes training automatically), or after training has finished. Accumulation resets on any camera,
  projection, channel or model change.
- Camera motion is shown immediately on the local proxy; the field layer fades in when the matching frame arrives, and
  the Train view shows the field's latency and staleness.
- Memory: on `torch.cuda.OutOfMemoryError` inside the render path the hook frees its buffers, halves the resolution
  cap and reports it; after three OOMs it suspends live rendering for the attempt. Other exceptions propagate
  unchanged.
- Encoding: JPEG (`cv2.imencode`, already a fork dependency) during motion, PNG for a lossless refined still.

**Snapshots** are opt-in per run (`off` by default, `on demand`, or `every N steps`) and otherwise driven by a
subscribed Train view. Mesh snapshots (SDF models) evaluate the SDF on a 128³–192³ grid (2.1–7.1 M points) inside the
object bound, or the fork's scene box for unmasked runs; the GPU evaluation runs within the budget, the result is
copied to CPU, and marching cubes and PLY writing run on a worker thread. The fork's `get_surface_sliding` needs
resolution % 512 == 0 (`utils/marching_cubes.py:41`), hence the hook's own small-grid path. Splat snapshots copy the
Gaussians to CPU on the training thread and serialise in the background with the existing exporter's layout and
filtering ([exporter.py](https://github.com/hummat/nerfstudio/blob/55a1f83025bb28cbf792760c9b79f9eb22c3a2e4/nerfstudio/scripts/exporter.py#L568-L645)).
Skipped or deferred snapshots are reported; retention keeps the last 10 per attempt.

**Measurement.** Overhead is end-to-end wall-clock time for a fixed number of steps with a fixed seed, hook off versus
on with a scripted camera path, because `TRAIN_RAYS_PER_SEC` is measured before `_update_viewer_state`
(`trainer.py:162–186`) and would not see the hook's cost. Gates, in priority order: training slowdown, then memory,
then frame rate and resolution (2.1 phases).

### 2.3 Native mode: hardware RT + DLSS + NVENC over WebRTC (P4, optional)

**SDKs on Linux (checked at source):**

| Component | Linux | Licence | Consequence |
|---|---|---|---|
| DLSS SR, Ray Reconstruction, Frame Generation | Linux x86_64 libraries ship in [NVIDIA/DLSS](https://github.com/NVIDIA/DLSS) 310.9.16 (`libnvidia-ngx-dlss.so`, `-dlssd.so`, `-dlssg.so`). The SR guide's engine requirement is D3D11/12 or Vulkan ([programming guide](https://github.com/NVIDIA/DLSS/blob/main/doc/DLSS_Programming_Guide_Release.pdf) §2.2); the SDK ships D3D and Vulkan helpers only ([include/](https://github.com/NVIDIA/DLSS/tree/main/include)); NGX's temporal features need explicit history resets ([`nvsdk_ngx_helpers_vk.h`](https://github.com/NVIDIA/DLSS/blob/main/include/nvsdk_ngx_helpers_vk.h#L64-L86)). FG: RTX 40+, Vulkan, the app paces generated frames ([FG guide](https://github.com/NVIDIA/DLSS/blob/main/doc/DLSS-FG%20Programming%20Guide.pdf)). | NVIDIA RTX SDKs License ([LICENSE.txt](https://github.com/NVIDIA/DLSS/blob/main/LICENSE.txt)), see the licence plan below. | Vulkan path only. |
| Vulkan ray tracing | `VK_KHR_ray_tracing_pipeline` in NVIDIA's Linux driver | Khronos API | Used. |
| OptiX | headers `LicenseRef-NvidiaProprietary` with distribution and hosted-use restrictions ([optix-dev](https://github.com/NVIDIA/optix-dev/blob/main/LICENSE.txt)) | proprietary | Not used, also not as a fallback. |
| NVENC | `nv-codec-headers` (MIT, Video Codec SDK 13.1, driver ≥610 for the newest headers) ([repo](https://github.com/FFmpeg/nv-codec-headers)); input resources are CUDA, OpenGL or DirectX, not Vulkan ([nvEncodeAPI.h](https://github.com/FFmpeg/nv-codec-headers/blob/master/include/ffnvcodec/nvEncodeAPI.h#L784-L812)); absent on A100/H100 ([matrix](https://developer.nvidia.com/video-encode-decode-support-matrix)) | MIT headers | Vulkan→CUDA interop, below. |
| WebRTC | libdatachannel (MPL-2.0), with an H.264 packetiser and RTCP chain in its [streamer example](https://github.com/paullouisageneau/libdatachannel/blob/master/examples/streamer/main.cpp#L209-L223) | MPL-2.0 | Used. |
| Python options (not used) | aiortc 1.18 (BSD-3) encodes with libx264 by default but already sends pre-encoded packets through `encoder.pack()` ([rtcrtpsender.py](https://github.com/aiortc/aiortc/blob/1.18.0/src/aiortc/rtcrtpsender.py#L471-L489)), so NVENC output from PyNvVideoCodec 3.0 (MIT, [PyPI](https://pypi.org/project/pynvvideocodec/)) could feed it; GStreamer `webrtcbin` + `nvh264enc` with CUDA memory ([docs](https://gstreamer.freedesktop.org/documentation/nvcodec/nvh264enc.html)). | | Relevant only if the field stream ever moves to WebRTC. |

**Base**: [nvpro-samples/vk_gaussian_splatting](https://github.com/nvpro-samples/vk_gaussian_splatting) (Apache-2.0)
at a pinned commit, built with the DLSS version that commit requests (CMake `DLSS_VERSION 310.5.0`,
[CMakeLists.txt](https://github.com/nvpro-samples/vk_gaussian_splatting/blob/main/CMakeLists.txt#L111-L116)). Its
2026.2 release loads glTF/GLB with PBR ([news](https://github.com/nvpro-samples/vk_gaussian_splatting#news),
[gltf_loader.cpp](https://github.com/nvpro-samples/vk_gaussian_splatting/blob/main/src/gltf_loader.cpp#L370-L389)) and
has a headless path ([main.cpp](https://github.com/nvpro-samples/vk_gaussian_splatting/blob/main/src/main.cpp#L56-L60)).
It is a testbed, not a streaming backend: DLSS is wired only as Ray Reconstruction and only for the RTX and hybrid
pipelines ([`isDlssSupportedPipeline`](https://github.com/nvpro-samples/vk_gaussian_splatting/blob/main/src/gaussian_splatting.h#L204-L208),
[dlss_wrapper.cpp](https://github.com/nvpro-samples/vk_gaussian_splatting/blob/main/src/dlss_wrapper.cpp#L269-L307)),
and headless mode renders a fixed frame count. Our diff therefore covers a long-running headless session, camera
control, Vulkan→CUDA interop, NVENC and WebRTC.

**Scope v1**: GLB meshes and native 3DGS PLY; RTX or hybrid pipeline with Ray Reconstruction; one browser peer.
Raster + DLSS-SR, SOG import and Frame Generation are separate later projects; FG stays an optional experiment (it adds
latency and encoder load and does not make the camera more responsive). The neural field is **not** rendered natively:
the P2 stream stays the field path, and native field upscaling would need motion vectors and stable history that a
training field does not provide.

**Frame path**: render into a Vulkan image exported with `VK_KHR_external_memory_fd`, imported into CUDA together with
an external semaphore on the same device ([CUDA Vulkan interop](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/graphics-interop.html#vulkan-interoperability)),
colour-converted to NV12 in CUDA into a bounded pool of NVENC input surfaces; no host readback (a spike proves it).

**Stream**: H.264 Constrained Baseline, packetization-mode 1 ([RFC 7742](https://www.rfc-editor.org/rfc/rfc7742.html));
Main, HEVC or AV1 only when negotiated. NVENC low-latency, no B-frames; IDR with SPS/PPS on connect and on PLI/FIR;
correct RTP timestamps; a bounded send queue; bitrate adaptation from RTCP feedback. Data channels: unordered,
unreliable "latest camera" and reliable "settings". Signaling through the web service's authenticated HTTP API, each
peer bound to one run and native session.

**Networking**: WebRTC media is UDP and does not follow an SSH port forward of the web port. Local and LAN use work
directly; Docker needs `--network host` or a published UDP port range with the host address announced as ICE
candidate. Remote use over SSH alone is not supported for native mode.

**Docker**: optional image `viewer/native/Dockerfile`, built locally with the user's DLSS SDK
(`--build-arg DLSS_SDK=…`), run with `NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics,video`
([container toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/docker-specialized.html)).
Whether NGX loads inside the container is a spike.

**Licence plan** (needs maintainer sign-off before P4 ships anything):
1. The repo contains no NVIDIA SDK files; `viewer/native/` (Apache-2.0 upstream + our MIT diff) builds against an SDK
   the user downloads and accepts from NVIDIA. No published binaries or images with DLSS.
2. §4(e): nothing outside `viewer/native/` links NGX, and the SDK is never relicensed or vendored.
3. Supplement §7.1(b): when DLSS is active the app shows the required NVIDIA attribution and marks in its About panel
   and the native view's start screen, following NVIDIA's trademark terms (§7.2–7.3; no combination marks without
   approval).
4. Supplement §3: no hosted/cloud service except on NVIDIA vGPU; the docs say so.
5. Supplement §4: notify NVIDIA before any commercial release that includes native mode.
6. A `viewer/native/NOTICE` records the above; P4 does not start before the maintainer signs off on it.

**Fallback**: without an RTX GPU, NVENC, the SDK, or a working spike, native mode reports itself unavailable with the
reason; the browser path (WebGPU path tracer) remains. There is no automatic proprietary fallback.

---

## 3. Static one-file export

`POST /api/exports` and `python -m mini_mesh_viewer export <run|dataset> -o out.html` write one HTML file that opens
offline by double-click in Chromium and Firefox (WebGL2 path; WebGPU used when present).

- **Code**: the web app built in `static` mode with `vite-plugin-singlefile` (MIT,
  [README](https://github.com/richardtallent/vite-plugin-singlefile#readme), which notes that it does not inline every
  asset or dynamic import). So the static build avoids dynamic imports and inlines the meshopt decoder
  ([GLTFLoader.setMeshoptDecoder](https://threejs.org/docs/pages/GLTFLoader.html#setMeshoptDecoder)), Spark's workers
  and WASM, fonts and shader chunks; a Playwright test opens the file with the network disabled in both browsers. The
  prebuilt template ships inside the wheel and the Docker image, so exports and `prep.html` work without Node.
- **Modes**: `fidelity` (default) embeds the original exported bytes (GLB, OBJ + MTL + textures, PLY meshes, point
  clouds, `splat.ply` or `.sog`). `preview` embeds a compressed copy (meshopt + AVIF, 2k textures) labelled as a
  preview in the UI; metrics and the GT error view always refer to the scored original, and the GT error view is
  disabled on preview geometry. Compression uses locked tools from `viewer/web` (`@gltf-transform/cli` 4.5,
  `@playcanvas/splat-transform` 3.13, both MIT) and needs Node at export time; it never runs `npx` against the
  registry. The preview keeps every triangle: it runs glTF Transform's single steps (`web_copy.py`, shared with the
  export's `*.web.glb`), since the `optimize` command simplifies
  ([cli.ts](https://github.com/donmccurdy/glTF-Transform/blob/main/packages/cli/src/cli.ts#L376-L406)). Meshopt still
  reorders and quantises
  ([meshopt.ts](https://github.com/donmccurdy/glTF-Transform/blob/main/packages/functions/src/meshopt.ts#L83-L91)),
  which is why preview is not the default.
- **Data**, base64 in `<script type="application/octet-stream">` blocks, decoded lazily: a sanitised manifest (preset,
  typed overrides, versions, stage timings, warnings, frame edges; no absolute paths, raw argv, environment or user
  names); capture sharpness curve; prep manifest, arrays and 256 px thumbnails (each embedded once); SfM cameras and
  ≤40k points; training scalars decimated to ≤2k points per series and the final eval images; the chosen result
  artifacts by role and revision (not by filename ranking); scores and GT only with `--with-gt` (GT meshes can be
  licence-restricted); `RoomEnvironment` lighting (HDRIs only when online).
- **Not included**: logs, checkpoints, full-resolution frames, live field, snapshots (opt-in `--with-snapshots`), the
  path tracer and OIDN weights.
- **Size**: the export reports its size broken down by section, accounting for base64's 4/3 expansion and the ~2–3 MB
  app bundle (estimate); `--max-mb` fails with that breakdown. 30 MB is the target for the fixture run, not a bound.
- `run.sh`'s end-of-`process` `prep.html` becomes this export with the capture, prep and SfM sections; if the template
  is missing it warns, as today when the preview fails.

---

## 4. Repository, tooling, tests, Docker, migration

### 4.1 Layout

```
viewer/
  backend/mini_mesh_viewer/
    __main__.py      mini-mesh-viewer --root DIR… [--host 127.0.0.1 --port 8008 --repo PATH]
    app.py           HTTP, SSE, live WS, auth (Host/Origin/session/CSRF)
    protocol.py      pydantic models (schema source)
    runs.py          RunSpec, overrides catalogue, RunSpec→argv, validation, discovery, dataset mode
    supervise.py     detached supervisor: process, log, sequencer, cancellation, adopt mode
    registry.py      private records of the attempts started here
    journal.py       journal reader/writer, recovery, SSE replay
    artifacts.py     registration, identity, reflink/copy, serving
    colmap_model.py  shared COLMAP binary reader (moved from clean_mesh.py, extended)
    frames.py        coordinate frames and camera model
    live.py          relay: browser WS ⇄ live.sock, credits
    nerf.py          the process that shows a finished NeRF
    export.py        one-file packer
    native.py        P4 supervisor and signaling
    static/          prebuilt web app + export template (wheel data)
  web/               package.json, package-lock.json, vite.config.ts, tsconfig.json, biome.json, src/{net,state,scene,render,views,static}
  native/            P4: CMake for the pinned vk_gaussian_splatting fork, Dockerfile, NOTICE
  protocol/schema.json
scripts/events.py, scripts/events.sh
```

The fork hook files live in the forks. The web service finds the pipeline through `--repo` (default: the checkout it
was installed from in editable mode, else `MINI_MESH_HOME`), and refuses to start without `scripts/run.sh` there.

### 4.2 Build tooling

- **Python**: uv. `[project.dependencies]` drops `gradio`, gains the web service's packages; the wheel ships
  `mini_mesh_viewer` including `static/` (today it ships only `webui.py`, `pyproject.toml:157–164`); console script
  `mini-mesh-viewer`; pyright and coverage move from `webui` to `mini_mesh_viewer`. CI installs the built wheel in a
  clean venv and starts it against a fixture root.
- **Web**: npm with a lockfile (Node LTS in `.nvmrc`), Vite 8, TypeScript, Biome, Vitest 5, Playwright 1.66
  (Chromium and Firefox). Exact pins for the GPU stack as one tested set: `three` 0.188, `@sparkjsdev/spark` 2.4.0,
  `three-gpu-pathtracer` 0.0.31, `three-mesh-bvh` 0.10.1, `oidn-webgpu` 0.7.1 plus its weight
  files; versions from the npm registry on 2026-12-21.
- **Make**: the dev bootstrap (`uv sync …` in the README) gains `npm ci --prefix viewer/web`; `make web` builds
  `static/`; `make protocol` regenerates; `make check` stays non-mutating (protocol diff in a temp dir, `npm run
  check` = biome + tsc + vitest).

### 4.3 Tests

Per `AGENTS.md` and `docs/agent/testing_patterns.md`: behaviour of our code, one scenario test per failure boundary
rather than many single assertions, no GPU or performance work in the default run (`testing_patterns.md:34–46`).

Default run (CPU, seconds each):

- **RunSpec → argv** matches `run.sh`'s contexts and flags; unknown overrides, unsafe names and roots outside `--root`
  are rejected; resume clears overwrites and refuses a missing checkpoint. Coverage of `test_webui.py`'s surviving
  behaviours is carried over before that file is deleted.
- **Supervisor lifecycle** (fake pipeline script that spawns a child and writes producer records): web service killed
  and restarted mid-run reattaches with no lost or doubled events; supervisor killed mid-run is adopted and the
  outcome comes from the exit record; stop during spawn, during the run and during a pause lease leaves no process
  behind. Docker cancellation is tested against a fake `docker` on `PATH`.
- **Journal**: replay while producers append, an interrupted final line, a duplicated producer line, a reconnect with
  a large backlog.
- **Artifacts**: a rewritten file returns 410 and a superseded event; a snapshot directory read before it is complete
  is not published; a glTF referencing a foreign URI is refused; symlink swaps cannot escape.
- **Security**: wrong `Host`, wrong `Origin`, missing session or CSRF header are refused on HTTP, SSE and WS.
- **Frames and projection**: round trips with non-central intrinsics, crop, distortion flag, a prior `applied_transform`
  with scale, and benchmark alignment, against `benchmark.py`'s camera round trip; depth-occlusion decisions as CPU
  math.
- **Producers match the schema**: emitter output and recorded hook fixtures validate against `schema.json`.
- **Existing producers**: `test_flags_the_bad_frames_first` and `test_run_is_placed_onto_ground_truth` move to the
  split outputs.
- **Live hook** (each fork, CPU, tiny model): model mode and RNG are restored after a cancelled and a failing render;
  a stale camera revision is never sent; the pause lease expires on disconnect; `LiveWriter` handles every writer
  event type; nothing renders without a client.
- **Web** (Vitest): event reducer (duplicates, gaps, attempts, cancelled runs), frame-graph composition, credit flow.
- **Playwright**: the fixture export opens offline in Chromium and Firefox and shows prep flags worst-first, compare
  panes with scores, and a meshopt GLB plus a SOG splat.

Opt-in GPU qualification (`make qualify`, not CI): tolerance-based image checks of our channel handling, projection
overlay alignment and depth occlusion on the reference machine; live-hook overhead and memory; path-tracer reference
comparisons; native-mode latency.

### 4.4 Docker

- The web service and supervisor run on the host and drive `docker/run.sh` as `webui.py` does. `docker/common.sh`
  gains: `-e MINI_MESH_ATTEMPT_DIR` (path under `/data`), the bind mount of the live IPC directory at `/run/mini-mesh`,
  and `--cidfile`/`--label` from the two new variables. The 7007 port publishing stays for the legacy viewer only.
- The image carries the prebuilt export template and the fork versions with `LiveConfig`.
- Native mode: separate, locally built image (2.3).

### 4.5 Migrated vs dropped

| From | Migrated | Dropped |
|---|---|---|
| `webui.py` | process-group stop, single active run (now a lock), resume/skip/overwrite checks, local/Docker modes, artifact priority as a default selection, ANSI stripping, `MINI_MESH_COMMAND_DISPLAY` | Gradio, the ~90-field form, `StageTracker`, free-form extra args, `--show`, the Ref-NeRF/appearance checkboxes (#53 deletes the flags), `gr.Model3D`, `web.py` alias; `tests/test_webui.py` after its behaviours are covered |
| `prep_viewer` | `build()`, flags, thresholds, deterministic sampling, thumbnails; split outputs; `prep.html` as reduced export | `prep_viewer.html`, CDN three.js |
| `benchmark_viewer` | `build()`, alignment, scores, GT GLB, pane naming; channel logic ported to TSL | `benchmark_viewer.html`, the symlink farm served by `http.server` |
| `clean_mesh.py` | COLMAP point reader moves to the shared module | its private copy |
| Docs | README "Web UI", `architecture.md`, `testing_patterns.md`, `AGENTS.md` (update the RunSpec mapping instead of `webui.py`), `docs/benchmark.md` "Viewing results" | issue #26 closes as superseded |

---

## 5. Phases

Reference machine for measured gates: RTX 4070 12 GB, Chrome on Wayland. Scenes: the benchmark scenes in
`docs/benchmark.md` (warrior on horseback for SDF) plus one splat scene.

### P1a: scene contract, inspection, parity, export

Scope: protocol (events, artifacts, frames, cameras), artifact registry and serving, dataset mode, COLMAP reader,
`prep_viewer --out-dir`, `benchmark_viewer` manifest, Prep/Compare/Result/SfM(final model) views, splat viewport,
TSL channels, static export with fidelity/preview modes, `prep.html` via the export, security layer, wheel packaging.

Acceptance:
- Opening any existing dataset shows its available artifacts; Prep matches `prep_viewer.build()` flags, order and
  warnings on the fixture and two real datasets; Compare reproduces `benchmark_viewer`'s placement and score table on
  the existing benchmark runs; Result shows every export kind.
- The fixture export opens offline in Chromium and Firefox (Playwright, network off).
- Then, and only then, `prep_viewer.html` and `benchmark_viewer.html` are deleted.

Independent of #53: all of P1a.

### P1b: supervisor, launcher, instrumentation, stage views

Scope: supervisor and sequencer, emitters in `run.sh` and stage scripts, `sharp_frames.py --scores`, COLMAP snapshot
watcher, SAM progress, Docker cidfile/label/IPC mount, preset launcher, Capture/SfM(live)/Prep(live) views,
scoring binding.

Acceptance:
- A run started from the browser executes the same argv as the CLI with the same preset and overrides (shown in the
  run header); stop leaves no process or container behind; resume continues from the last checkpoint as a new attempt.
- Every stage transition appears in the browser within 1 s; browser reload, web-service restart and supervisor kill
  mid-run each recover the full state with no lost or doubled events.
- The SfM view shows at least one intermediate revision on a 150-frame COLMAP run, with earlier cameras moving.
- `make check` green; `webui.py`, Gradio and `test_webui.py` are removed once the launcher covers the CLI's preset
  flow.

Before #53: supervisor, sequencer, emitters, Docker changes and stage views can land; the launcher form,
`--list-presets --json` consumption and the deletion of `webui.py` wait for #53, so there is never a second run
configuration grammar.

### P2: live training

Order: telemetry (scalars, eval images, checkpoints) → SDF field preview → snapshots → nerfstudio adapter.

Acceptance (measured on the reference machine, fixed seed, wall clock):
- Scalars update at ≥1 Hz; eval images appear at each `steps_per_eval_image`.
- Training slowdown with the hook enabled and no client: <1%. With a client moving the camera at `train_share` 0.9:
  ≤10%. Peak VRAM ≤ training peak + 1 GB.
- Experiments (reported, not gates): achieved field frame rate and height while moving (the old target was 15 fps at
  240 px, which needs ~15 M preview rays/s within a 10% share), and time to a refined still under a pause lease.
- Snapshots, when enabled, stay within the same budget and report skips.

Measured before the reports were charged to the budget, with the `object` preset (`neus-grid`) on an RTX 4070, steps 200 to 1200, fixed seed, three rounds. The wall
clock of equal runs varied by 5 to 9 % because other work shared the CPU, which hides a 1 % effect, so the overhead is
the time spent in the hook divided by the time spent outside it:

| Run | Wall clock, mean and deviation | In the hook | Peak allocated / reserved |
|---|---|---|---|
| hook off | 144.9 ± 12.2 s | none | 4.58 / 5.89 GB |
| no client | 140.5 ± 6.8 s | 0.06 to 0.10 % | 4.58 / 6.04 GB |
| camera moving, `train_share` 0.9 | 160.9 ± 13.8 s | 9.8 to 10.0 % | 4.58 / 6.04 GB |
| snapshot every 200 steps | 143.6 s (one run) | 0.5 %, none skipped | 4.58 / 6.04 GB |

Scalars came every 0.54 s, at most 1.2 s apart. While the camera moves a frame is 120 px high, comes every 4.5 to 6 s
and shows the camera of 0.4 to 0.6 s before. The model renders 35,000 rays/s with all samples and 68,000 as a draft
(45.7 dB against the full render), so the 15 M rays/s above are out of reach. With training held, a 1280 x 720 view
shows 237 px after 2 s, 478 px after 8 s and the first full-size pass after 35 s. All 16 passes would take about seven
minutes and were not measured.

With everything on the budget, one run each with the camera moving and without a client: 9.9 % and 0.06 % in the hook,
at the same memory.

*With surfaces in the browser* (the section on SDF trainings in 2.2), on the same card with the `preview` preset, a
figure that covers a tenth of the picture, and a view of 1280 x 720. Before, on this scene: the first picture after a
move took 4.9 s (median of 15, 2.2 to 5.9 s without the first of all) and had 192 x 120 pixels; one of 1512 x 945 took
32 s with the training held.

| | surface every | picture | training slower at 3 % / 10 % / 40 % |
|---|---|---|---|
| moving | 1.2 s, 1.1 s, 1.2 s | the surface, turned by the browser at 60 fps | 0 % / 11 % / 4 % |
| stopping every 7.5 s | 7.7 s, 3.1 s, 1.1 s | about 550 x 310 after 0.1 to 0.4 s, full size after 0.6 to 1.2 s | 3 % / 18 % / 19 % |
| at rest | 10 s, 2.9 s, 1.1 s | full size, as often as the surface | 2 % / 7 % / 21 % |
| hidden | none | none | the measure for the others: 7.1 it/s |

One run, 20 to 40 s for each entry. Ten stretches of 15 s without a viewer varied by 4 % (standard deviation), and the
surface costs the same at 10 and 40 %, so single percentages are no better than that. A view that keeps
moving and stopping takes more than its share because each stop is served on credit. In the browser 0.3 s of rest and
the time the view takes to roll out come on top: the first picture was there 1.2 to 2.3 s after the button was released,
the full one after 2.2 to 3.8 s.

What a surface costs, in milliseconds: SDF grid, surface nets and one query per vertex on the GPU, packing on a thread.

| Cells | grid | nets | vertices | packing | size |
|---|---|---|---|---|---|
| 96 | 22 | 3 | 14 | 9 | 0.26 MB |
| 128 | 49 | 3 | 17 | 17 | 0.47 MB |
| 192 | 164 | 3 | 17 | 32 | 1.09 MB |
| 256 | 380 | 3 | 15 | 54 | 1.93 MB |

A picture of 1000 x 1000 pixels takes the model's own renderer 26 to 27 s and this one 0.3 to 0.4 s: 0.1 s to find the
13 % of the rays that meet the object, the rest for 12 to 16 samples on each. Against the model's own picture it has 45 to 50 dB at
steps 500 to 5000, and 35 to 41 dB on the object alone. The rim is the weak part (27 to 31 dB, opacity 0.04 to 0.05 too
low), which shows as a slightly rough outline when enlarged.

Two runs of 400 steps that nobody watched differ by 5.00e-4 of the size of their weights, since the GPU does not
repeat itself exactly; one with a restless viewer at 40 % differs from the first of them by 4.99e-4. On the CPU
the weights are equal. The memory for the copy of the weights was not measured.

The `splat` preset (`splatfacto-mcmc`, 2 rounds, steps 500 to 2500, everything on the budget) on the same machine:

| Run | Wall clock | In the hook | Peak allocated / reserved |
|---|---|---|---|
| hook off | 16.0, 16.1 s | none | 0.43 / 0.47 GB |
| no client | 16.0, 16.2 s | 0.23, 0.27 % | 0.43 / 0.52 GB |
| camera moving, `train_share` 0.9 | 17.5, 18.3 s | 10.05, 10.04 % | 0.43 / 0.52 GB |

As a share of all the time, which is what `train_share` limits, a moving camera takes 9.1 %. By the wall clock these two
runs were 9 and 14 % slower than those without the hook. All 25 evaluation images arrived, five of five snapshots were
made, and scalars were at most 1.0 s apart. Moving frames came 10 to 11 times per second, half of them at least 490 px
high, with the camera of 0.03 s before. A held 1280 x 720 view had its 16 passes after 0.14 s.

Before #53: telemetry relay and Train view against recorded fixtures; the hook merges after fork v0.12.0.

### P3: quality

Scope: Render view (path tracer, OIDN), GT error view. The upscaler was measured and left out (2.1).

Acceptance:
- Fixed reference scenes with fixed lighting, materials and output settings; a path-traced still at a set spp budget
  is compared against a 16× spp reference plus a visual review. `npm run quality` in `viewer/web` does this for 256
  spp, lit and clay, on a machine with WebGPU. First measurement: RMSE 0.0066 and 0.0061 raw, 0.0048 and 0.0028
  denoised, of a display range of 1; the threshold is 0.01.
- GT error colours match `surface_distance()` on fixture vertices.
- In a WebGL2-only browser every P1/P2 feature works and P3 controls state why they are off.

Can start any time.

### P4: native RT + DLSS stream

Spikes first, each go/no-go: (1) DLSS-RR in a long-running headless session on Linux; (2) the same in Docker;
(3) Vulkan→CUDA→NVENC without host readback; (4) browser decode and feedback (PLI, bitrate) with libdatachannel.

Acceptance (scope v1: one GLB or 3DGS PLY, RTX/hybrid + RR, one peer):
- 1080p60 to a browser on the LAN; transport and decode timing from [WebRTC stats](https://www.w3.org/TR/webrtc-stats/),
  and motion-to-photon ≤80 ms on wired Ethernet measured with an instrumented on-screen marker and a high-speed camera.
- Without RTX, NVENC or the SDK, the app stays fully usable and says why native mode is off.
- Licence plan signed off by the maintainer before anything ships.

Frame Generation, raster + SR and native field upscaling are not part of P4 acceptance. Can start before #53.

---

## 6. Risks (each with a recommendation)

1. **Spark is WebGL-only.** Keep it in its own viewport behind `SplatLayer`; revisit when spark#394 lands or Radix is
   stable.
2. **WebGPU availability on Linux.** WebGL2 is first-class for everything except path tracing and upscaling; the
   capability panel says which backend runs and why.
3. **Young WebGPU libraries.** Pin the GPU stack as one tested set; each library behind one module; none in P1/P2.
4. **Training slowdown and VRAM on 12 GB.** One wall-clock budget for all live work, credits, opt-in snapshots, OOM
   back-off; measure end to end.
5. **Restart safety.** Detached supervisor, single journal writer, explicit seq, adopt mode, tested by killing each
   process.
6. **Fork churn from #53.** Land `LiveConfig` after v0.12.0, additive.
7. **DLSS licence.** The licence plan in 2.3; maintainer sign-off before P4 ships.
8. **DLSS headless/in Docker unproven.** Spikes first; if they fail, native mode is reported unavailable and the browser
   path stays. No OptiX substitute.
9. **Local attack surface** (a page in another tab can reach localhost). Host/Origin checks, session cookie, CSRF,
   typed overrides, registered artifacts only.
10. **WebRTC across Docker/SSH.** Document host networking or a UDP range; native mode is LAN/local only.
11. **Schema drift** across bash, Python, two forks, TS. One pydantic source, generated schema and types, fixture
    validation, versions on every record.
12. **Coordinate mistakes.** Named frames and directed edges from the producer that knows them; round-trip tests.
13. **COLMAP version differences.** Probe options in the execution environment; parsed progress is advisory; final
    model always works.
14. **Mutable dataset files.** Content identity, reflinks or superseded marking; never serve new bytes under old IDs.
15. **Export fidelity and size.** Fidelity by default, labelled preview, size breakdown.
16. **Native fork maintenance.** Pinned upstream commit, narrow v1 scope; the diff includes session lifecycle,
    synchronisation and encoder integration, so budget for it.

Open questions, with the answer this design assumes:

- **Preset grammar**: whatever #53 decides. The app needs `--list-presets --json` to list the presets *and* their
  allowed overrides, so it never defines either itself.
- **Radix instead of Spark**: not now; reconsider once an alternative meets the format, quality and stability needs.
- **Field over WebRTC**: no; binary WebSocket first, revisited only if measurements call for it.
- **Concurrent runs**: one per machine, enforced by the lock.
- **DLSS licence plan**: needs sign-off before P4.

