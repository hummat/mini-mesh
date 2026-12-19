"""Blender side of scripts/benchmark.py. Runs inside Blender, never imported by the pipeline.

    blender -b --factory-startup --python-exit-code 1 \
        --python scripts/benchmark_blender.py -- <mode> ...

Modes:
  normalize ASSET OUT_GLB OUT_NPZ --height-mm H
      upright asset to millimetres, base on z=0, centred in x/y
  geometry MESH OUT_NPZ
      world-space triangles of MESH as loaded here
  render MESH CAMERAS OUT_DIR [--matrix 16 floats] [--plane] [--hdri HDR] [--samples N] [--paint]
      Cycles device from $CYCLES_DEVICE: AUTO (default; first GPU backend with a device, else
      CPU), CPU, OPTIX, CUDA, HIP, ONEAPI or METAL

All coordinates are Blender world coordinates after import. `geometry` and `render` load meshes
the same way, so a transform estimated on `geometry` output applies unchanged to `render` input.
A .blend opens as itself, reduced to what its camera renders (`rendered_objects`).

CAMERAS is JSON {"frames": [{name, w, h, fx, fy, cx, cy, c2w}]}: c2w is 4x4 with OpenCV axes
(x right, y down, z forward), intrinsics in the COLMAP pixel convention (pixel (i, j) covers
[i, i+1) x [j, j+1)). Without --hdri, materials are rendered unlit: each Principled BSDF is
replaced by an emission of its base colour, so a render shows the texture as stored. With --hdri
they keep their authored PBR under that equirectangular environment, scaled to HDRI_MEAN mean
radiance, with shadows and interreflections; a frame's optional light_z_deg turns the light by
that angle about z. With --paint, an asset that has no image texture and no varying vertex colour
gets a procedural paint (see `paint_untextured`); textured assets render unchanged.
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix

CV_TO_BLENDER_CAMERA = np.diag([1.0, -1.0, -1.0, 1.0])
HDRI_MEAN = 0.5  # mean radiance over the sphere; a uniform sky of 0.5 lights white paper to 0.5
PAINTS = (  # linear RGB
    (0.25, 0.03, 0.02),  # red
    (0.55, 0.45, 0.30),  # bone
    (0.08, 0.12, 0.22),  # blue
    (0.15, 0.07, 0.03),  # leather
    (0.05, 0.12, 0.04),  # green
    (0.35, 0.35, 0.37),  # steel
)


def load(path: Path) -> list:
    """Empty the scene, import PATH, return its mesh objects."""
    ext = path.suffix.lower()
    if ext == ".blend":
        bpy.ops.wm.open_mainfile(filepath=str(path))
        return rendered_objects()
    bpy.ops.wm.read_factory_settings(use_empty=True)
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


def rendered_objects() -> list:
    """Objects of the open .blend that its camera sees, with the render state of collections,
    objects and modifiers (subdivision levels included) made the viewport state, so `triangles`
    returns the rendered geometry."""
    hidden: set[str] = set()

    def walk(layer, off: bool) -> None:
        off = off or layer.exclude or layer.collection.hide_render
        if off:
            hidden.add(layer.collection.name)
        else:
            layer.hide_viewport = False
        for child in layer.children:
            walk(child, off)

    walk(bpy.context.view_layer.layer_collection, False)
    objs = [
        o
        for o in bpy.context.scene.objects
        if o.type in {"MESH", "CURVE", "SURFACE", "FONT", "META"}
        and not o.hide_render
        and o.visible_camera
        and any(c.name not in hidden for c in o.users_collection)
    ]
    for c in bpy.data.collections:
        c.hide_viewport = c.name in hidden
    for o in objs:
        o.hide_viewport = False
        o.hide_set(False)
        for m in o.modifiers:
            m.show_viewport = m.show_render
            if m.type in {"SUBSURF", "MULTIRES"}:
                m.levels = m.render_levels
    bpy.context.view_layer.update()
    return objs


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


def paint_untextured(meshes: list) -> None:
    """Paint MESHES if no material has an image texture and no colour attribute varies, since a
    uniform colour leaves multi-view matching nothing but the silhouette. Voronoi cells of about
    3 mm, each in one of PAINTS, scaled by noise down to about 0.1 mm, in world millimetres, so the
    paint stays on the surface from every camera."""
    for mat in bpy.data.materials:
        if mat.node_tree and any(n.type == "TEX_IMAGE" and n.image for n in mat.node_tree.nodes):
            return
    for obj in meshes:
        for attr in obj.data.color_attributes:
            rgba = np.empty(len(attr.data) * 4, np.float32)
            attr.data.foreach_get("color", rgba)
            if np.ptp(rgba.reshape(-1, 4)[:, :3], axis=0).max() > 1e-3:
                return
    mat = bpy.data.materials.new("benchmark_paint")
    nt = mat.node_tree
    for node in list(nt.nodes):
        if node.type != "OUTPUT_MATERIAL":
            nt.nodes.remove(node)
    out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
    pos = nt.nodes.new("ShaderNodeNewGeometry").outputs["Position"]
    cells = nt.nodes.new("ShaderNodeTexVoronoi")
    cells.inputs["Scale"].default_value = 0.3
    pick = nt.nodes.new("ShaderNodeSeparateColor")  # one uniform random value per cell
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = "CONSTANT"
    elements = ramp.color_ramp.elements
    while len(elements) < len(PAINTS):
        elements.new(1.0)
    for i, (element, rgb) in enumerate(zip(elements, PAINTS, strict=True)):
        element.position, element.color = i / len(PAINTS), (*rgb, 1.0)
    fine = nt.nodes.new("ShaderNodeTexNoise")
    fine.inputs["Scale"].default_value = 3.0
    fine.inputs["Detail"].default_value = 6.0
    shade = nt.nodes.new("ShaderNodeMapRange")  # noise 0.3-0.7 to brightness 0.7-1.3
    shade.inputs["From Min"].default_value, shade.inputs["From Max"].default_value = 0.3, 0.7
    shade.inputs["To Min"].default_value, shade.inputs["To Max"].default_value = 0.7, 1.3
    scaled = nt.nodes.new("ShaderNodeVectorMath")
    scaled.operation = "SCALE"
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Roughness"].default_value = 0.6
    nt.links.new(pos, cells.inputs["Vector"])
    nt.links.new(pos, fine.inputs["Vector"])
    nt.links.new(cells.outputs["Color"], pick.inputs["Color"])
    nt.links.new(pick.outputs["Red"], ramp.inputs["Fac"])
    nt.links.new(fine.outputs["Fac"], shade.inputs["Value"])
    nt.links.new(ramp.outputs["Color"], scaled.inputs["Vector"])
    nt.links.new(shade.outputs["Result"], scaled.inputs["Scale"])
    nt.links.new(scaled.outputs["Vector"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    for obj in meshes:
        obj.data.materials.clear()
        obj.data.materials.append(mat)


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


def add_ground_plane(lit: bool) -> None:
    """Feature-rich ground at z=0 so SfM has background texture, as a table would give: emissive
    unlit, diffuse when LIT so it takes the object's shadow."""
    bpy.ops.mesh.primitive_plane_add(size=4000.0, location=(0.0, 0.0, -0.05))
    plane = bpy.context.active_object
    mat = bpy.data.materials.new("benchmark_ground")
    nt = mat.node_tree
    for node in list(nt.nodes):
        if node.type != "OUTPUT_MATERIAL":
            nt.nodes.remove(node)
    out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
    coord = nt.nodes.new("ShaderNodeTexCoord")
    fine = nt.nodes.new("ShaderNodeTexNoise")
    fine.inputs["Scale"].default_value = 0.3
    fine.inputs["Detail"].default_value = 15.0
    coarse = nt.nodes.new("ShaderNodeTexVoronoi")
    coarse.inputs["Scale"].default_value = 0.05
    add = nt.nodes.new("ShaderNodeVectorMath")
    add.operation = "ADD"
    half = nt.nodes.new("ShaderNodeVectorMath")
    half.operation = "SCALE"
    half.inputs["Scale"].default_value = 0.5
    for i, tex in enumerate((fine, coarse)):
        nt.links.new(coord.outputs["Object"], tex.inputs["Vector"])
        nt.links.new(tex.outputs["Color"], add.inputs[i])
    nt.links.new(add.outputs["Vector"], half.inputs[0])
    if lit:
        shader = nt.nodes.new("ShaderNodeBsdfPrincipled")
        shader.inputs["Roughness"].default_value = 0.9
        nt.links.new(half.outputs["Vector"], shader.inputs["Base Color"])
        nt.links.new(shader.outputs["BSDF"], out.inputs["Surface"])
    else:
        shader = nt.nodes.new("ShaderNodeEmission")
        nt.links.new(half.outputs["Vector"], shader.inputs["Color"])
        nt.links.new(shader.outputs["Emission"], out.inputs["Surface"])
    plane.data.materials.append(mat)


def hdri_world(path: Path):
    """Light the scene with the equirectangular HDRI at PATH, scaled to mean radiance HDRI_MEAN
    over the sphere; returns the mapping node whose z rotation turns the light."""
    world = bpy.data.worlds.new("benchmark_world")
    bpy.context.scene.world = world
    nt = world.node_tree
    for node in list(nt.nodes):
        if node.type != "OUTPUT_WORLD":
            nt.nodes.remove(node)
    out = next(n for n in nt.nodes if n.type == "OUTPUT_WORLD")
    env = nt.nodes.new("ShaderNodeTexEnvironment")
    env.image = bpy.data.images.load(str(path))
    w, h = env.image.size
    px = np.empty(w * h * 4, np.float32)
    env.image.pixels.foreach_get(px)
    lum = (px.reshape(h, w, 4)[..., :3] @ np.array([0.2126, 0.7152, 0.0722], np.float32)).mean(1)
    cos_lat = np.cos((np.arange(h) + 0.5) / h * np.pi - np.pi / 2)  # rows weighted by solid angle
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = HDRI_MEAN * cos_lat.sum() / float((lum * cos_lat).sum())
    coord = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    nt.links.new(coord.outputs["Generated"], mapping.inputs["Vector"])
    nt.links.new(mapping.outputs["Vector"], env.inputs["Vector"])
    nt.links.new(env.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    return mapping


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
    if args.paint:
        paint_untextured(meshes)
    light = hdri_world(args.hdri) if args.hdri else None
    if light is None:
        emissive(meshes)
    if args.plane:
        add_ground_plane(lit=light is not None)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    use_device(scene, os.environ.get("CYCLES_DEVICE", "AUTO").upper())
    scene.cycles.samples = args.samples or (128 if light else 16)
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = light is not None
    scene.cycles.max_bounces = 8 if light else 0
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
        if light:
            # The mapping rotates the lookup direction, so the light turns the opposite way.
            light.inputs["Rotation"].default_value[2] = -math.radians(frame.get("light_z_deg", 0.0))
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
    p.add_argument("--hdri", type=Path, help="light with this HDRI and keep the PBR materials")
    p.add_argument("--samples", type=int, help="default 16 unlit, 128 (denoised) with --hdri")
    p.add_argument("--paint", action="store_true", help="paint an untextured asset procedurally")
    args = parser.parse_args(argv)
    if args.mode == "normalize":
        normalize(args)
    elif args.mode == "geometry":
        save_npz(args.out_npz, load(args.mesh))
    else:
        render(args)


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])
