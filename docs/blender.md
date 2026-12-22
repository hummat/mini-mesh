# mini-mesh exports in Blender

How to open splats, textured meshes and the photo cameras in [Blender](https://www.blender.org). Everything here
was imported and rendered with Blender 5.3.1 and default import options unless noted. The files are in the run
directory, `train/<name>/<model>/run/`.

## Gaussian splats

Blender 5.3 reads splats without an add-on: **File > Import > Stanford PLY** on `splat.ply` or `splat.clean.ply`.
The result is a point cloud that keeps the view-dependent colour. We rendered it with Cycles; according to the
release notes EEVEE works as well, and SPZ files import too.

Blender cannot write splats back, and _Apply Transform_ does not work on them, so move the object, not its data.
The [5.3 release notes](https://developer.blender.org/docs/release_notes/5.3/rendering/) list the limits.

Older versions need an add-on. [3DGS Render](https://github.com/Kiri-Innovation/3dgs-render-blender-addon) by KIRI
Engine is maintained and covers Blender 5.1 and 5.2 in version 5.1.0. We have not tested it.

## Textured meshes

| File | What arrives in Blender | Orientation |
|------|-------------------------|-------------|
| `mesh.clean.glb` | Mesh and table cap with base colour, occlusion, roughness and metallic maps, and a normal map if the mesh was reduced | Lies on its side |
| `mesh.glb` | The same for the mesh before cleanup | Lies on its side |
| `mesh.clean.web.glb` | A compressed copy for web pages | Not readable; use `mesh.clean.glb` |
| `mesh.obj` | Base colour and normal map | Lies on its side with default options |
| `mesh.ply`, `mesh_retopo.ply` | Geometry only; `mesh_retopo.ply` keeps its quads | Upright |

mini-mesh works with Z up, and so does Blender. The glTF importer expects Y up and turns the mesh by 90°. To
turn it back:

- **GLB:** select everything you imported, set the rotation of the `world` empty to -90° about X, then choose
  **Object > Apply > Rotation**. Without the last step the camera paths below end up in the wrong place.
- **OBJ:** set _Forward Axis_ to Y and _Up Axis_ to Z in the import dialog.

After that the mesh, the splat and the photo cameras of one run share a coordinate system.

## Camera paths

Nerfstudio's [Blender add-on](https://docs.nerf.studio/extensions/blender_addon.html) converts between Blender
cameras and Nerfstudio camera paths. Download
[`nerfstudio_blender.py`](https://github.com/nerfstudio-project/nerfstudio/blob/main/nerfstudio/scripts/blender/nerfstudio_blender.py)
and install it with **Edit > Preferences > Add-ons > Install from Disk**. The add-on has not changed since January
2024 and still works in Blender 5.3.

**From mini-mesh to Blender.** Write the cameras of a run's photos as a camera path:

```bash
scripts/camera_path.py /path/to/train/<name>/<model>/run    # writes camera_path.json there
```

The script needs only Python and NumPy, so in a checkout `uv run python scripts/camera_path.py ...` works on runs
trained in Docker too. An SDF run must have been exported without `--no-clean`, since the cameras come from the
cleanup's `mesh_frame.json`.

In Blender, import the splat or mesh and open _Nerfstudio Add-on_ in the render properties. Choose that object as
the _NeRF Representation_, pick `camera_path.json` under _Nerfstudio Camera Generator_ and press _Create Camera from
JSON_. You get one animated camera with a frame per photo, in file name order. Lens distortion and an off-centre
principal point are not part of the format, so a photo placed behind the render can be off by a few pixels.

**From Blender to mini-mesh.** Animate a camera around the imported object, press _Generate JSON File_ under
_Nerfstudio Path Generator_, and render the resulting `camera_path_blender.json` from the trained model:

```bash
# splats and NeRF
ns-render camera-path --load-config <run>/config.yml --camera-path-filename camera_path_blender.json \
  --output-path flight.mp4
# SDF runs
sdf-render --load-config <run>/config.yml --traj filename --camera-path-filename camera_path_blender.json \
  --output-path flight.mp4
```

For SDF runs use `mesh.ply` as the reference object, or a GLB or OBJ turned upright as described above.
