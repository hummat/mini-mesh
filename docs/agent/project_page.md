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
shows one card for them, the one that comes first in `models.json`, and their pages have a switch. Put the splats
first for a place or a vehicle in its surroundings, and the mesh first for other objects.

**A splat full of needles** is a `.sog` of version 3, the default of `splat-transform`, and Spark 2.4 reads version 2.
Pass `--sog-version 2` when you write one by hand, as `scripts/export.sh` does.

A place needs a `view` with the camera (`eye`), what it turns about (`target`) and two things that hide where nobody
filmed: `limits`, the angles and distances the photos were taken from, and `clear`, the radius about the target that
stays sharp while all beyond it is blurred (`src/render/splat_blur.ts`). Take them from the photo cameras
(`nerfstudio_cameras` in `scripts/camera_path.py`), and put the target on the surface: with a guessed depth the camera
turns about thin air.

Three more fields fill the lower part of a model's page:

- `compare` puts a photo beside the model with an edge to drag. It names the `photo`, its number as `frame`, and its
  `camera` in the frame of the model's file (`c2w` by rows, `fy`, `cx`, `cy`, `w`, `h`, in pixels). `add` then draws the
  model through that camera. `sdf_cameras` and `nerfstudio_cameras` in `scripts/camera_path.py` give `c2w`, and
  `transforms.json` the rest. A NeRF has `at` instead, the second of its film that stands where the photo was taken.
  `part` shows only a part of a place, for example without the visitors at its top.
- `truth` is for pictures rendered from a known model. `path` is a `.glb` of the result whose vertices have their
  distance to the exact surface as red, from 0 to `scale` percent of the object's size; `rows` are the measured values.
  The page then has an **Error** button. Leave surface that no picture shows out of the values: the closed underside of
  a helmet that is open in the original made a mean of 0.18 % read as 2.55 %.
- `stages` are pictures of the steps, each with `title`, `about` and `path`.

`overlay` on a splat puts the mesh of the same place among the splats, with the buttons **Off**, **Colour**, **Shape**
and **Wireframe**. It names the mesh's `slug` and the `matrix` from its file to the splat's, by rows. Fit the matrix to
the photo cameras of both runs, which agree exactly when both used the same camera solve. Fit it again when the mesh's
file moves, for example after you have turned it upright.

The project page shows the models under `stage` in `models.json`, the first one open. `npm run site compare SLUG` picks
the model whose comparison it shows.

**The headless browser shows an empty model:** Chromium without a window draws nothing on a WebGPU canvas. Add `?webgl`
to the address, as `add` does. A WebGL context is also lost when Chromium first asks for WebGPU, so ask for an adapter
once and wait a moment before opening the page.
