"""Blender side of scripts/benchmark.py. Runs inside Blender, never imported by the pipeline.

    blender -b --factory-startup --python-exit-code 1 \
        --python scripts/benchmark_blender.py -- <mode> ...

Modes:
  normalize ASSET OUT_GLB OUT_NPZ --height-mm H
      upright asset to millimetres, base on z=0, centred in x/y
  geometry MESH OUT_NPZ
      world-space triangles of MESH as loaded here
  render MESH CAMERAS OUT_DIR [--matrix 16 floats] [--plane] [--samples N]
      Cycles device from $CYCLES_DEVICE: AUTO (default; first GPU backend with a device, else
      CPU), CPU, OPTIX, CUDA, HIP, ONEAPI or METAL

All coordinates are Blender world coordinates after import. `geometry` and `render` load meshes
the same way, so a transform estimated on `geometry` output applies unchanged to `render` input.

CAMERAS is JSON {"frames": [{name, w, h, fx, fy, cx, cy, c2w}]}: c2w is 4x4 with OpenCV axes
(x right, y down, z forward), intrinsics in the COLMAP pixel convention (pixel (i, j) covers
[i, i+1) x [j, j+1)). Materials are rendered unlit: each Principled BSDF is replaced by an
emission of its base colour, so a render shows the texture as stored.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix

CV_TO_BLENDER_CAMERA = np.diag([1.0, -1.0, -1.0, 1.0])


def load(path: Path) -> list:
    """Empty the scene, import PATH, return its mesh objects."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    ext = path.suffix.lower()
    if ext in {".glb", ".gltf"}:
        bpy.ops.import_scene.gltf(filepath=str(path))
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=str(path))
    elif ext == ".ply":
        bpy.ops.wm.ply_import(filepath=str(path))
    else:
        raise SystemExit(f"unsupported mesh format: {path}")
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not meshes:
        raise SystemExit(f"no mesh in {path}")
    return meshes


def triangles(meshes: list) -> tuple[np.ndarray, np.ndarray]:
    """World-space vertices (V, 3) and triangle indices (F, 3) of all meshes, modifiers applied."""
    deps = bpy.context.evaluated_depsgraph_get()
    verts, faces, offset = [], [], 0
    for obj in meshes:
        ev = obj.evaluated_get(deps)
        me = ev.to_mesh()
        me.calc_loop_triangles()
        v = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", v)
        f = np.empty(len(me.loop_triangles) * 3, np.int32)
        me.loop_triangles.foreach_get("vertices", f)
        m = np.array(ev.matrix_world)
        verts.append(v.reshape(-1, 3).astype(np.float64) @ m[:3, :3].T + m[:3, 3])
        faces.append(f.reshape(-1, 3).astype(np.int64) + offset)
        offset += len(me.vertices)
        ev.to_mesh_clear()
    return np.concatenate(verts), np.concatenate(faces)


def transform_scene(matrix: np.ndarray) -> None:
    """Left-multiply every root object's world matrix, moving whole hierarchies."""
    m = Matrix(matrix.tolist())
    for obj in bpy.context.scene.objects:
        if obj.parent is None:
            obj.matrix_world = m @ obj.matrix_world
    bpy.context.view_layer.update()


def save_npz(path: Path, meshes: list) -> None:
    verts, faces = triangles(meshes)
    np.savez(path, vertices=verts, faces=faces)


def normalize(args: argparse.Namespace) -> None:
    verts, _ = triangles(load(args.asset))
    lo, hi = verts.min(0), verts.max(0)
    s = args.height_mm / (hi[2] - lo[2])
    m = np.eye(4)
    m[:3, :3] *= s
    m[:3, 3] = -s * np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    transform_scene(m)
    for obj in [o for o in bpy.context.scene.objects if o.type in {"CAMERA", "LIGHT"}]:
        bpy.data.objects.remove(obj)
    bpy.ops.export_scene.gltf(filepath=str(args.out_glb), export_format="GLB")
    # Re-import so the saved triangles are exactly what `geometry` and `render` will see.
    save_npz(args.out_npz, load(args.out_glb))


def emissive(meshes: list) -> None:
    """Route each material's base colour (texture, colour attribute or constant) to emission."""
    for obj in meshes:
        if not any(obj.data.materials):
            mat = bpy.data.materials.new("benchmark_untextured")
            nt = mat.node_tree
            for node in list(nt.nodes):
                if node.type != "OUTPUT_MATERIAL":
                    nt.nodes.remove(node)
            out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
            emit = nt.nodes.new("ShaderNodeEmission")
            if obj.data.color_attributes:
                col = nt.nodes.new("ShaderNodeVertexColor")
                attrs = obj.data.color_attributes
                col.layer_name = attrs.active_color_name or attrs[0].name
                nt.links.new(col.outputs["Color"], emit.inputs["Color"])
            else:
                emit.inputs["Color"].default_value = (0.5, 0.5, 0.5, 1.0)
            nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
            obj.data.materials.clear()
            obj.data.materials.append(mat)
    for mat in bpy.data.materials:
        nt = mat.node_tree
        if nt is None:
            continue
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        outs = [n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"]
        if bsdf is None or not outs:
            continue
        out = next((n for n in outs if n.is_active_output), outs[0])
        emit = nt.nodes.new("ShaderNodeEmission")
        base = bsdf.inputs["Base Color"]
        if base.is_linked:
            nt.links.new(base.links[0].from_socket, emit.inputs["Color"])
        else:
            emit.inputs["Color"].default_value = base.default_value
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])


def add_ground_plane() -> None:
    """Feature-rich emissive ground at z=0 so SfM has background texture, as a table would give."""
    bpy.ops.mesh.primitive_plane_add(size=4000.0, location=(0.0, 0.0, -0.05))
    plane = bpy.context.active_object
    mat = bpy.data.materials.new("benchmark_ground")
    nt = mat.node_tree
    out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
    coord = nt.nodes.new("ShaderNodeTexCoord")
    fine = nt.nodes.new("ShaderNodeTexNoise")
    fine.inputs["Scale"].default_value = 0.3
    fine.inputs["Detail"].default_value = 15.0
    coarse = nt.nodes.new("ShaderNodeTexVoronoi")
    coarse.inputs["Scale"].default_value = 0.05
    shaders = []
    for tex in (fine, coarse):
        emit = nt.nodes.new("ShaderNodeEmission")
        emit.inputs["Strength"].default_value = 0.5
        nt.links.new(coord.outputs["Object"], tex.inputs["Vector"])
        nt.links.new(tex.outputs["Color"], emit.inputs["Color"])
        shaders.append(emit.outputs["Emission"])
    add = nt.nodes.new("ShaderNodeAddShader")
    nt.links.new(shaders[0], add.inputs[0])
    nt.links.new(shaders[1], add.inputs[1])
    nt.links.new(add.outputs["Shader"], out.inputs["Surface"])
    plane.data.materials.append(mat)


def set_camera(cam, scene, frame: dict, target: np.ndarray) -> None:
    w, h, fx, fy = frame["w"], frame["h"], frame["fx"], frame["fy"]
    scene.render.resolution_x, scene.render.resolution_y = w, h
    # Blender's vertical focal length is fx * aspect_x / aspect_y; both aspects must stay >= 1.
    aspect_x, aspect_y = (fy / fx, 1.0) if fy >= fx else (1.0, fx / fy)
    scene.render.pixel_aspect_x, scene.render.pixel_aspect_y = aspect_x, aspect_y
    cam.data.sensor_fit = "HORIZONTAL"
    cam.data.sensor_width = 36.0
    cam.data.lens = fx * 36.0 / w
    cam.data.shift_x = (w / 2 - frame["cx"]) / w
    cam.data.shift_y = (frame["cy"] - h / 2) * (aspect_y / aspect_x) / w
    c2w = np.array(frame["c2w"], dtype=np.float64)
    dist = float(np.linalg.norm(c2w[:3, 3] - target))
    cam.data.clip_start, cam.data.clip_end = dist * 1e-3, dist * 1e3
    cam.matrix_world = Matrix((c2w @ CV_TO_BLENDER_CAMERA).tolist())


def use_device(scene, name: str) -> None:
    """Render on the Cycles backend NAME; AUTO takes the first GPU backend that has a device."""
    if name == "CPU":
        scene.cycles.device = "CPU"
        return
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for backend in ("OPTIX", "CUDA", "HIP", "ONEAPI", "METAL") if name == "AUTO" else (name,):
        try:
            prefs.compute_device_type = backend
        except TypeError:  # backend not built into this Blender
            continue
        prefs.refresh_devices()
        if any(d.type == backend for d in prefs.devices):
            for d in prefs.devices:
                d.use = d.type == backend
            scene.cycles.device = "GPU"
            return
    if name != "AUTO":
        raise SystemExit(f"no Cycles {name} device")
    scene.cycles.device = "CPU"


def render(args: argparse.Namespace) -> None:
    meshes = load(args.mesh)
    if args.matrix:
        transform_scene(np.array(args.matrix, dtype=np.float64).reshape(4, 4))
    verts, _ = triangles(meshes)
    target = (verts.min(0) + verts.max(0)) / 2
    emissive(meshes)
    if args.plane:
        add_ground_plane()
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    use_device(scene, os.environ.get("CYCLES_DEVICE", "AUTO").upper())
    scene.cycles.samples = args.samples
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 0
    scene.render.film_transparent = not args.plane
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB" if args.plane else "RGBA"
    scene.render.image_settings.color_depth = "8"
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0
    cam = bpy.data.objects.new("benchmark_camera", bpy.data.cameras.new("benchmark_camera"))
    scene.collection.objects.link(cam)
    scene.camera = cam
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for frame in json.loads(args.cameras.read_text())["frames"]:
        set_camera(cam, scene, frame, target)
        scene.render.filepath = str(args.out_dir / f"{frame['name']}.png")
        bpy.ops.render.render(write_still=True)


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="benchmark_blender.py")
    sub = parser.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("normalize")
    p.add_argument("asset", type=Path)
    p.add_argument("out_glb", type=Path)
    p.add_argument("out_npz", type=Path)
    p.add_argument("--height-mm", type=float, required=True)
    p = sub.add_parser("geometry")
    p.add_argument("mesh", type=Path)
    p.add_argument("out_npz", type=Path)
    p = sub.add_parser("render")
    p.add_argument("mesh", type=Path)
    p.add_argument("cameras", type=Path)
    p.add_argument("out_dir", type=Path)
    p.add_argument("--matrix", type=float, nargs=16)
    p.add_argument("--plane", action="store_true")
    p.add_argument("--samples", type=int, default=16)
    args = parser.parse_args(argv)
    if args.mode == "normalize":
        normalize(args)
    elif args.mode == "geometry":
        save_npz(args.out_npz, load(args.mesh))
    else:
        render(args)


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])
