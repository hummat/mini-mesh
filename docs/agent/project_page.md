# Project page and gallery

The source is `viewer/web/site/`. It draws models with the app's own 3D view (`viewer/web/src/render/`), so check the
site after changes there. `models.json` lists every public model; a result that is not in it is not on the site.

Models and pictures are not in git. They lie in a local folder, the store, and are uploaded to object storage. Their
names contain a hash of the content, so browsers may keep them for good.

All commands run in `viewer/web`, with the store named once:

```bash
export MINI_MESH_SITE_STORE=/path/to/store
npm run site add /path/to/entry.json        # add a model, or replace the one with the same slug
npm run site remove garden-gnome            # take it out
npm run site build                          # write site-dist/ to look at, with the models from the store
npm run site upload remote:bucket/folder    # rclone: upload what is listed, delete what was taken out
npm run site build -- --assets https://example.com/folder/   # the pages to publish
```

The live site has its models in `r2:hummat-assets/mini-mesh`, served from `https://assets.hummat.com/mini-mesh/`. Its
pages are the content of `site-dist/`, built with that address, on the branch `gh-pages`. Upload the models first, then
push the pages, so that no page asks for a file that is not there yet.

**A published page asks for scripts that are gone:** `rsync -a` skips a page whose size and time match the old one, and
the hashes in the file names all have the same length. Copy `site-dist/` with `rsync -a --checksum --delete --exclude .git`.

`add` makes the small copy for the web, the preview pictures and the twelve views of the gallery card. It needs `uv`,
a graphics card and Playwright's Chromium (`npx playwright install chromium`). It reads one file per model:

```json
{
  "slug": "garden-gnome",
  "title": "Garden gnome",
  "about": "A garden gnome with a lantern, rebuilt from rendered pictures.",
  "source": "renders",
  "command": "docker/run.sh renders/ sfm process --mask rembg \\\n  train --preset object-best",
  "pictures": 84,
  "minutes": 33,
  "credit": { "title": "Garden Gnome", "by": "Bhargav Kubal", "licence": "CC0", "url": "https://polyhaven.com/a/garden_gnome" },
  "colour": "#2f5d73",
  "up": "z",
  "view": 30,
  "download": true,
  "path": "/path/to/run/mesh.clean.glb",
  "triangles": 200000,
  "inputs": ["/path/to/images/0004.png"]
}
```

`site/catalogue.ts` explains the fields. A model from `scripts/create.py` says under `generated` what made it and which
sides are made up; `drawings` there shows the pictures an image model drew for it. `where` names a public place; leave
it out for anything filmed at home. `command` is what a reader runs for the same kind of result: take it from the
record of the run, and say under `besides` what was done outside of it.

`path` is a textured `.glb`, a `.sog`, or the `camera_path.mp4` of a NeRF, whose page shows the film. The file decides
the label: mesh, splats or NeRF, and "generated" for all with that field. `triangles` reduces a larger mesh first,
since the web copy keeps every triangle; aim for less than 4 MB. Scans have `up` `z`, generated models `y`.

Show only the best result of each kind. Several kinds of one object or place get the same `thing`: the gallery then
shows one card for them, the one that comes first in `models.json`, and their pages have a switch.

A place needs a `view` with the camera (`eye`), what it turns about (`target`) and two things that hide where nobody
filmed: `limits`, the angles and distances the photos were taken from, and `clear`, the radius about the target that
stays sharp while all beyond it is blurred (`src/render/splat_blur.ts`). Take them from the photo cameras
(`nerfstudio_cameras` in `scripts/camera_path.py`), and put the target on the surface: with a guessed depth the camera
turns about thin air.

The project page shows the models under `stage` in `models.json`, the first one open. `npm run site steps STEPS.json`
replaces the pictures of its slider: a photo, and the model's colour, shape, normals and wireframe drawn through that
photo's camera. The file names them as `photo`, `model`, `shape`, `normals` and `wire`, next to the model's `slug` and
the number of the `frame`.

**The headless browser shows an empty model:** Chromium without a window draws nothing on a WebGPU canvas. Add `?webgl`
to the address, as `add` does. A WebGL context is also lost when Chromium first asks for WebGPU, so ask for an adapter
once and wait a moment before opening the page.
