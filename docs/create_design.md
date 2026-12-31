# Create: design

How `scripts/create.py` makes a model from pictures (issue #57). [create.md](create.md) is the guide for users. This
page is for whoever extends the command or builds its screens in the app.

## Commands

| command | does | writes |
|---|---|---|
| `install [BACKEND]` | shows the licences, asks, installs the generator | `.local/create/<backend>/` with `installed.json` (what was accepted, when) |
| `photo PROJECT PICTURE` | `new`, `views --draw`, a look by the user, `review accept`, `model --backend tripo` | as those |
| `new PROJECT [SIDE=]PICTURE...` | copies the pictures and masks the object | `pictures/`, `masked/`, `create.json` |
| `views PROJECT [SIDE...]` | asks for the missing sides; `--draw` has them drawn; `--redraw-front` asks for the front photo again, sharp | `views/<side>.txt` (the prompt), `views/requests.json` |
| `review PROJECT SIDE accept\|redo\|replace\|skip` | takes or drops a picture of a missing side or of a redrawn front, or leaves it out | the decision in `create.json`; dropped pictures in `views/rejected/` |
| `model PROJECT` | cameras, generation, clean-up | `models/<n>/` |
| `status PROJECT` | nothing | |

All but `install` take `--json`. They then print the project's state on stdout; progress and errors go to stderr, and
a command that could not do its work exits with 1 and one `[ERROR]:` line.

## Files of a project

`create.json` is replaced in one step, so it can be read at any time. Per view it holds the side, azimuth (degrees
from the front towards the object's own left), elevation, origin (`given` or `generated`), state, picture, its
SHA-256, how it was masked, the tool that made it and every decision with its time and note. A view is `requested`
until someone puts `views/<side>.png` (or `.jpg`, `.webp`) there, which `status` reports as `proposed`, and `accepted`
after the review. `model` refuses to start while a picture waits for a decision, and builds without the sides that
have none.

`--redraw-front` (on `photo` and `views`) adds `redraw` to the front view, which must be a given photo: `side`,
`azimuth`, `origin` (`redrawn`), `state` (`requested`, `accepted` or `skipped`), `prompt` (`views/front.txt`),
`history` and `drawn`. It is drawn, listed in `views/requests.json` and reviewed like a side, from the photo alone, with
the proposal in `views/front.png`. While it is `requested`, `model` refuses to start. Accepting it writes
`pictures/front-redrawn.png` and `masked/front-redrawn.png`, sets the view's `picture`, `masked`, `sha256`, `by` and
`origin` (`redrawn`) to those, and keeps the photo's own values under `photo`; `redo` and `skip` put them back. The
record next to a model therefore says `redrawn` and the image model for the front. `photo` compares the picture it is
given with `photo.sha256`. The sides are drawn from whichever front is accepted at that time.

`scan` in `create.json` is the scan that the first picture is a photo of, relative to the project: the nearest folder
above the picture with a `transforms.json` or `sparse/`. The app lists the model with the results of that scan.

`views/requests.json` lists what is wanted: side, azimuth, prompt file, the pictures to attach and where to save the
answer. A person can work from it as well as a program. The back is asked for first, from the given pictures and the
details (`details` in `create.json`, from `--detail`); left and right from the front and the back, with a mannequin seen
from that side as the third picture (`views/turned/<side>.png`, copied when the prompt that speaks of it is written).

`--draw` does the same as such a person, with `scripts/generators/nano-banana/generate.py`. Its job in
`views/orders/<n>/job.json` has `backend`, `prompt`, `images` (path and SHA-256, numbered as the prompt does; masked
where there is a mask) and `output`, the proposal in `views/`. The drawer always makes 2K pictures.

`models/<n>/` holds `job.json` (what the generator got), `mesh_frame.json` (the cameras, as a scan's export writes
them), `raw.glb`, `log.txt`, `<project>.generated.glb` and `<project>.generated.json`: models with revisions, seed,
settings, the pictures' hashes, times and peak memory. The label, models, seed and hashes are also in the GLB itself,
under `asset.extras.mini_mesh`.

## Cameras

A generator that projects pixels into space needs to know where each picture was taken from. Several photos go
through MapAnything (`pair_prior.py poses`, the network `sfm --pair-prior` uses), which predicts their directions to
about 10°. Generated views get the direction of the side they are named after. If all photos have a name, both ways
are tried. `create_cameras.py` shifts the cameras until all outlines agree on one shape, since neither source knows
the framing, and `auto` keeps the way that explains more of the outlines. That share is in the record
(`outlines_agree`), and under 75% `model` warns. It hardly notices swapped sides on four pictures.

## Generators

A generator is a folder in `scripts/generators/` with `install.sh FOLDER` and `generate.py`, plus an entry in
`BACKENDS` with its licences. `model --backend NAME` picks one and `DEFAULT_BACKEND` sets the default. `generate.py
job.json` runs in the generator's own environment (`FOLDER/env/bin/python`). The job gives

- `views`: the masked pictures with their cameras, the front first. The frame is glTF's, y up and the front towards +z;
- `centre` and `size` of the object, and `reach`, half the side of the cube turned like the first camera that holds it;
- `seed`, `faces`, `texture` and `output`.

It writes the mesh to `output` in the same frame, and `result.json` with `models`, `settings`, `times`, `gpu_gib` and
`ram_gib`. The clean-up is the scan's `clean_mesh.py` without a table: it drops loose parts under 5% of the surface
unless two masks support them.

A generator online is an entry in `SERVICES` (price with its source, name of the key's variable, what the user should
know) and a `generate.py` with its dependencies in the header, which `uv` runs. Tripo H3.5 on fal.ai is the only one. Its
job has `backend`, `seed`, `faces` (or null), `output` and `views` with name, picture and the picture's SHA-256, without
cameras. It turns the mesh into the same frame, front towards +z, and nothing cleans it afterwards. `create.py` then
sets the metalness of its materials to 0 unless `--no-matte` is given.

Every order goes through `confirm`, which shows the price and what the project has cost so far and returns only when the
user types yes or has passed `--max-usd`, and `book`, which writes it to `costs.jsonl` before it is sent. Paid commands
hold a lock on `PROJECT/.lock`.

`generators/fal_order.py` writes `request.json` with endpoint, price and time, sends the order once and adds its number.
A `request.json` without a number stops every paid command until the user adds the number or passes `--order-again`,
which renames it to `request.lost.json`. With a number, the same job takes up that order instead of placing a new one:
a model until its `.generated.json` is written, a drawing until its `result.json` is. A request the service turned down
becomes `request.failed.json`.

## The app

The app starts these commands and reads the files. It needs no second implementation of any step. What the backend
has to gain first:

- run `create.py` under the supervisor that runs `run.sh`, so that one lock covers both and a create run can be stopped;
- stages for a create run (`pictures`, `views`, `model`, `clean`) next to the six of a scan in `protocol.py`, and
  records from `create.py` and `generate.py` through `events.py`;
- accept a picture upload into `views/`, and serve masked pictures, proposals and rejected pictures.
