#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#     "numpy<2",
#     "open3d>=0.19",
#     "opencv-python-headless>=4.9",
#     "pillow>=10",
#     "pycolmap>=3.10",
#     "scikit-image>=0.22",
#     "scipy>=1.11",
#     "torch>=2.4,<2.16",  # 2.16 cannot load the legacy-format LPIPS weights torchmetrics ships
#     "torchmetrics[image]>=1.4",
#     "torchvision>=0.19",
# ]
#
# [tool.uv]
# sources = { torch = { index = "pytorch-cpu" }, torchvision = { index = "pytorch-cpu" } }
#
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""Ground truth for real benchmark scenes of LEGO models in LDraw format (docs/benchmark.md).

  mesh MODEL OUT.ply       flatten an .ldr/.mpd model into one triangle mesh in mm, and write
                           OUT.labels.npz with each face's submodel
  shell IN.ply OUT.ply     keep the faces a ray from outside can hit (drops hidden interiors)
  fit SCENE                re-pose the model's top-level submodels to the scene's masks
  hinge SCENE MODEL OUT    fit one hinge angle of MODEL to a scene, write the turned model
  drop SCENE NEW_STEM      drop faces from a scene's GT, keeping model, labels and fits consistent
  overlay SCENE OUT.jpg    GT silhouette against the masks on held-out photos

LDraw axes are kept throughout (-y up) and 1 LDU = 0.4 mm. A model's labels live next to it as
<model>.labels.npz: face_label (index into names per face), faces (the model's faces, so a mesh
that lost faces on import still matches by vertex triple) and names (the path of nested
submodels each face comes from, '' for the main model's own parts). SCENE is a benchmark scene
built with `benchmark.py real --gt-mesh MODEL.ply`.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark as bench  # noqa: E402

LDU_MM = 0.4
# Fits compare silhouettes on a grid this many pixels coarse.
STEP = 4
MAX_EVAL_PTS = 30_000


# --- LDraw ----------------------------------------------------------------------------------------


def index_library(root: Path) -> dict[str, Path]:
    """Lower-case LDraw reference names ('3001.dat', 's/3001s01.dat', '48/4-4cyli.dat') of the
    .dat files in parts/, p/ and models/ of the library ROOT."""
    out: dict[str, Path] = {}
    for sub in ("parts", "p", "models"):
        base = root / sub
        if base.is_dir():
            for p in base.rglob("*.dat"):
                out.setdefault(p.relative_to(base).as_posix().lower(), p)
    return out


def read_mpd(path: Path) -> tuple[str, dict[str, list[str]]]:
    """Main subfile name and every '0 FILE' block of PATH (one block named after it otherwise)."""
    lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    blocks: dict[str, list[str]] = {}
    current, main = path.name.lower(), None
    for line in lines:
        tok = line.split(maxsplit=2)
        if len(tok) >= 3 and tok[0] == "0" and tok[1] == "FILE":
            current = tok[2].strip().replace("\\", "/").lower()
            main = main or current
            blocks.setdefault(current, [])
        elif tok[:2] == ["0", "NOFILE"]:
            current = None
        elif current is not None:
            blocks.setdefault(current, []).append(line)
    return main or path.name.lower(), blocks


def ldraw_triangles(
    model: Path, files: dict[str, Path]
) -> tuple[list[tuple[np.ndarray, str]], set[str]]:
    """Triangles (N, 3, 3) of MODEL in LDU, split by the path of nested submodels each comes from,
    and the names of referenced files found neither in MODEL nor in FILES. Submodels are the
    MPD's blocks not named .dat, i.e. the groups a builder can pose; parts (inline or from FILES)
    are flattened into the submodel that places them. Lines, colours and BFC are ignored."""
    main_name, blocks = read_mpd(model)
    cache: dict[str, np.ndarray] = {}
    missing: set[str] = set()

    def lines_of(name: str) -> list[str] | None:
        if name in blocks:
            return blocks[name]
        # BrickLink Studio writes some parts under their BrickLink id ('bl_3171.dat'); where that id
        # is also an LDraw file, use it
        path = files.get(name) or (files.get(name[3:]) if name.startswith("bl_") else None)
        return path.read_text(encoding="utf-8-sig", errors="replace").splitlines() if path else None

    def prim(tok: list[str]) -> np.ndarray | None:
        """Triangles of a type 3 or 4 line."""
        if tok[:1] == ["3"] and len(tok) >= 11:
            return np.array(tok[2:11], float).reshape(1, 3, 3)
        if tok[:1] == ["4"] and len(tok) >= 14:
            q = np.array(tok[2:14], float).reshape(4, 3)
            return np.stack([q[[0, 1, 2]], q[[0, 2, 3]]])
        return None

    def placement(tok: list[str]) -> tuple[str, np.ndarray, np.ndarray]:
        """Referenced name, matrix and offset of a type 1 line."""
        x, y, z, a, b, c, d, e, f, g, h, i = map(float, tok[2:14])
        name = " ".join(tok[14:]).replace("\\", "/").lower()
        return name, np.array([[a, b, c], [d, e, f], [g, h, i]]), np.array([x, y, z])

    def flatten(name: str) -> np.ndarray:
        """Triangles of NAME in its own coordinates."""
        if name in cache:
            return cache[name]
        lines = lines_of(name)
        if lines is None:
            missing.add(name)
            cache[name] = np.zeros((0, 3, 3))
            return cache[name]
        tris = []
        for line in lines:
            tok = line.split()
            if not tok:
                continue
            if tok[0] == "1" and len(tok) >= 15:
                child, m, t = placement(tok)
                sub = flatten(child)
                if len(sub):
                    tris.append(sub @ m.T + t)
            elif (p := prim(tok)) is not None:
                tris.append(p)
        cache[name] = np.concatenate(tris) if tris else np.zeros((0, 3, 3))
        return cache[name]

    def submodel(name: str, path: str) -> list[tuple[np.ndarray, str]]:
        out: list[tuple[np.ndarray, str]] = []
        for line in blocks[name]:
            tok = line.split()
            if tok[:1] == ["1"] and len(tok) >= 15:
                child, m, t = placement(tok)
                if child in blocks and not child.endswith(".dat"):
                    out += [(s @ m.T + t, p) for s, p in submodel(child, f"{path}/{child}")]
                elif len(sub := flatten(child)):
                    out.append((sub @ m.T + t, path))
            elif (p := prim(tok)) is not None:
                out.append((p, path))
        return out

    return submodel(main_name, ""), missing


def ldraw_mesh(
    model: Path, files: dict[str, Path]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], set[str]]:
    """MODEL as one mesh in mm: welded vertices, faces without degenerate triangles, each face's
    label (index into the sorted submodel paths), the paths, and the missing files."""
    groups, missing = ldraw_triangles(model, files)
    names = sorted({p for _, p in groups})
    tris = np.concatenate([t for t, _ in groups]) * LDU_MM
    labels = np.concatenate([np.full(len(t), names.index(p)) for t, p in groups])
    verts, faces = np.unique(np.round(tris.reshape(-1, 3), 4), axis=0, return_inverse=True)
    faces = faces.reshape(-1, 3)
    keep = (
        (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    )
    return verts, faces[keep], labels[keep], names, missing


def labels_path(model: Path) -> Path:
    return model.with_suffix(".labels.npz")


def save_labels(model: Path, face_label: np.ndarray, faces: np.ndarray, names) -> None:
    np.savez(labels_path(model), face_label=face_label, faces=faces, names=np.asarray(names))


def write_ply(path: Path, verts: np.ndarray, faces: np.ndarray) -> None:
    header = (
        f"ply\nformat binary_little_endian 1.0\nelement vertex {len(verts)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        f"element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n"
    )
    face_rec = np.zeros(len(faces), dtype=[("n", "u1"), ("i", "<i4", 3)])
    face_rec["n"], face_rec["i"] = 3, faces
    with open(path, "wb") as fh:
        fh.write(header.encode())
        fh.write(verts.astype("<f4").tobytes())
        fh.write(face_rec.tobytes())


def mesh(args: argparse.Namespace) -> None:
    libs = args.lib or ([Path(os.environ["LDRAWDIR"])] if os.environ.get("LDRAWDIR") else [])
    if not libs:
        raise SystemExit("no LDraw library: pass --lib DIR or set $LDRAWDIR")
    files: dict[str, Path] = {}
    for d in args.parts:
        files.update({p.name.lower(): p for p in d.glob("*.dat")})
    for lib in libs:
        for k, v in index_library(lib).items():
            files.setdefault(k, v)
    verts, faces, labels, names, missing = ldraw_mesh(args.model, files)
    for k, p in enumerate(names):
        print(f"  {np.sum(labels == k):8d} faces  {p or '(main model)'}")
    if missing:
        print(f"{len(missing)} missing files:", " ".join(sorted(missing)[:40]))
    extent = np.round(verts.max(0) - verts.min(0), 1)
    print(f"{len(faces)} triangles, {len(verts)} vertices, extent mm {extent}")
    save_labels(args.out, labels, faces, names)
    write_ply(args.out, verts, faces)


def shell(args: argparse.Namespace) -> None:
    """Orthographic ray grids from DIRS directions spread over the sphere; a face survives if any
    ray hits it first."""
    import open3d as o3d

    m = o3d.io.read_triangle_mesh(str(args.inp))
    verts, faces = np.asarray(m.vertices), np.asarray(m.triangles)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(m))
    centre = (verts.min(0) + verts.max(0)) / 2
    radius = np.linalg.norm(verts.max(0) - verts.min(0)) / 2 * 1.01
    # Fibonacci sphere of view directions.
    i = np.arange(args.dirs) + 0.5
    phi, theta = np.arccos(1 - 2 * i / args.dirs), np.pi * (1 + 5**0.5) * i
    dirs = np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], 1)
    g = np.arange(-radius, radius, args.step_mm)
    uu, vv = [a.ravel() for a in np.meshgrid(g, g)]
    hit = np.zeros(len(faces), bool)
    for d in dirs:
        a = np.cross(d, [0, 0, 1] if abs(d[2]) < 0.9 else [1, 0, 0])
        a /= np.linalg.norm(a)
        b = np.cross(d, a)
        origins = centre - radius * d + uu[:, None] * a + vv[:, None] * b
        rays = np.hstack([origins, np.broadcast_to(d, origins.shape)]).astype(np.float32)
        ids = scene.cast_rays(o3d.core.Tensor(rays))["primitive_ids"].numpy()
        hit[ids[ids != scene.INVALID_ID]] = True
    print(f"kept {hit.sum()} of {len(faces)} faces ({hit.mean():.1%}), {len(dirs)} directions")
    used, new_faces = compact(faces, hit, len(verts))
    out = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(verts[used]), o3d.utility.Vector3iVector(new_faces)
    )
    o3d.io.write_triangle_mesh(str(args.out), out)
    if labels_path(args.inp).exists():
        lab = np.load(labels_path(args.inp))
        assert len(lab["face_label"]) == len(faces), "labels do not belong to this mesh"
        save_labels(args.out, lab["face_label"][hit], new_faces, lab["names"])


def compact(faces: np.ndarray, keep: np.ndarray, n_verts: int) -> tuple[np.ndarray, np.ndarray]:
    """The vertices the faces KEEP use, and those faces renumbered to them."""
    used = np.unique(faces[keep])
    remap = np.full(n_verts, -1)
    remap[used] = np.arange(len(used))
    return used, remap[faces[keep]]


# --- Scenes ---------------------------------------------------------------------------------------


def load_scene(scene: Path) -> tuple[dict, dict[str, np.ndarray]]:
    """scene.json of SCENE and every frame's mask, held-out frames included."""
    from PIL import Image

    ref = scene / "reference"
    meta = json.loads((ref / "scene.json").read_text())
    held = set(meta["heldout"])
    masks = {}
    for f in meta["frames"]:
        d = ref / "heldout" if f["name"] in held else scene / "input" / "masks"
        masks[f["name"]] = (
            np.array(Image.open(d / f"{f['name']}.png").convert("RGBA"))[..., 3] > 127
        )
    return meta, masks


def scene_labels(meta: dict, faces: np.ndarray, n_verts: int) -> tuple[np.ndarray, list[str]]:
    """Each face's label in the labels of the scene's GT model (-1 where the model has no such
    face), and the label names. Blender's import can drop duplicate faces but keeps the vertex
    order, so faces are matched by vertex triple."""
    model = Path(meta["gt_mesh"])
    if not labels_path(model).exists():
        raise SystemExit(f"no {labels_path(model)}: build the scene from `ldraw_gt.py mesh` output")
    lab = np.load(labels_path(model))

    def keys(f: np.ndarray) -> np.ndarray:
        s = np.sort(f.astype(np.int64), 1)
        return (s[:, 0] * n_verts + s[:, 1]) * n_verts + s[:, 2]

    lab_keys = keys(lab["faces"])
    srt = np.argsort(lab_keys)
    pos = np.clip(np.searchsorted(lab_keys[srt], keys(faces)), 0, len(srt) - 1)
    found = lab_keys[srt][pos] == keys(faces)
    return np.where(found, lab["face_label"][srt][pos], -1), [str(n) for n in lab["names"]]


def fit(args: argparse.Namespace) -> None:
    import cv2
    import open3d as o3d
    from scipy.optimize import minimize
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation

    ref = args.scene / "reference"
    meta, masks = load_scene(args.scene)
    k = max(1, len(meta["frames"]) // 40)
    fit_frames, test = meta["frames"][::k], meta["frames"][k // 2 :: k]
    small = {name: m[STEP // 2 :: STEP, STEP // 2 :: STEP] for name, m in masks.items()}
    kernel = np.ones((3, 3), np.uint8)

    # Always start from the global fit: `real` writes it to gt_mesh.npz, and an applied fit
    # moves it to gt_mesh_global.npz.
    gl = np.load(ref / ("gt_mesh_global.npz" if meta.get("gt_parts_fit") else "gt_mesh.npz"))
    verts, faces = gl["vertices"], gl["faces"]
    face_label, names = scene_labels(meta, faces, len(verts))
    # Top-level submodels; faces without a label go with the main model.
    top = np.array(["/".join(n.split("/")[:2]) if n else "" for n in names] + [""])[face_label]
    model = np.asarray(o3d.io.read_triangle_mesh(meta["gt_mesh"]).vertices)
    scale = np.linalg.norm(np.ptp(verts, 0)) / np.linalg.norm(np.ptp(model, 0))
    thr = 0.5 * scale  # contact distance: 0.5 model mm in scene units

    tri = verts[faces]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    group_names = sorted(set(top), key=lambda g: -area[top == g].sum())
    gverts = {g: np.unique(faces[top == g]) for g in group_names}
    pts = {}
    for i, g in enumerate(group_names):
        n = max(1500, int(300_000 * area[top == g].sum() / area.sum()))
        pts[g] = bench.sample_surface(verts, faces[top == g], n, seed=i)[0]

    # Submodels in contact form a tree, rooted at the main model's own parts.
    trees = {g: cKDTree(verts[gverts[g]]) for g in group_names}
    root = "" if "" in gverts else group_names[0]
    parent: dict[str, str | None] = {root: None}
    pivot: dict[str, np.ndarray] = {}
    order = [root]
    queue = deque([root])

    def attach(g: str, p: str, near: np.ndarray) -> None:
        parent[g] = p
        pivot[g] = near.mean(0)
        order.append(g)
        queue.append(g)

    while len(parent) < len(group_names):
        while queue:
            p = queue.popleft()
            for g in group_names:
                if g in parent:
                    continue
                d, _ = trees[p].query(verts[gverts[g]], distance_upper_bound=thr)
                if (d < thr).sum() >= 3:
                    attach(g, p, verts[gverts[g]][d < thr])
        if len(parent) < len(group_names):  # no contact left: attach the closest remaining group
            d, g, p = min(
                (trees[p].query(verts[gverts[g]])[0].min(), g, p)
                for g in group_names
                if g not in parent
                for p in parent
            )
            dd, _ = trees[p].query(verts[gverts[g]])
            print(
                f"  {g or '(main model)'} touches nothing; attached to {p or '(main model)'} "
                f"at {d / scale:.1f} model mm"
            )
            attach(g, p, verts[gverts[g]][dd <= d + 1e-9])
    children = {g: [h for h in order if parent.get(h) == g] for g in group_names}

    def subtree(g: str) -> list[str]:
        out = [g]
        for h in children[g]:
            out += subtree(h)
        return out

    def grid(p: np.ndarray, f: dict, shape: tuple[int, int]) -> np.ndarray:
        uv, z = bench.project(p, f)
        u, v = np.floor(uv[z > 0] / STEP).astype(int).T
        ok = (u >= 0) & (u < shape[1]) & (v >= 0) & (v < shape[0])
        out = np.zeros(shape, bool)
        out[v[ok], u[ok]] = True
        return out

    def iou(fixed: list[np.ndarray], p: np.ndarray) -> float:
        out = []
        for f, fo in zip(fit_frames, fixed, strict=True):
            m = small[f["name"]]
            sil = (fo | grid(p, f, m.shape)).astype(np.uint8)
            sil = cv2.morphologyEx(sil, cv2.MORPH_CLOSE, kernel) > 0
            out.append((sil & m).sum() / max((sil | m).sum(), 1))
        return float(np.mean(out))

    def outside(p: np.ndarray) -> float:
        bad = total = 0
        for f in fit_frames:
            uv, z = bench.project(p, f)
            u, v = np.floor(uv).astype(int).T
            ok = (z > 0) & (u >= 0) & (u < f["w"]) & (v >= 0) & (v < f["h"])
            bad += (~masks[f["name"]][v[ok], u[ok]]).sum()
            total += ok.sum()
        return bad / max(total, 1)

    test_before = bench.silhouette_iou(np.vstack(list(pts.values())), test, masks, STEP)
    sfm = cKDTree(np.asarray(o3d.io.read_point_cloud(str(ref / "points.ply")).points))

    def inliers(p: np.ndarray) -> float:
        return float((sfm.query(p, distance_upper_bound=8 * thr)[0] < 8 * thr).mean())

    rng = np.random.default_rng(0)
    motion = {g: np.eye(4) for g in group_names}
    print(
        f"{len(group_names)} groups, root {root or '(main model)'}, contact {thr:.2f} scene units"
    )
    subtree_area = {g: sum(area[top == h].sum() for h in subtree(g)) for g in group_names}
    for g in sorted(order[1:], key=lambda g: -subtree_area[g]):  # parents before their children
        sub = subtree(g)
        moving = np.vstack([pts[h] for h in sub])
        out = outside(moving)
        if out <= args.min_out:
            continue
        ev = moving[rng.choice(len(moving), min(len(moving), MAX_EVAL_PTS), replace=False)]
        rest = np.vstack([pts[h] for h in group_names if h not in sub])
        fixed = [grid(rest, f, small[f["name"]].shape) for f in fit_frames]
        c = pivot[g]

        def move(x: np.ndarray, c=c) -> np.ndarray:
            rot = Rotation.from_rotvec(x[:3]).as_matrix()
            return bench.similarity(1.0, rot, c - rot @ c)

        def score(x: np.ndarray, ev=ev, fixed=fixed, move=move) -> float:
            return iou(fixed, bench.apply(move(x), ev))

        before = iou(fixed, ev)
        axes = rng.normal(size=(150, 3))
        axes = (
            axes
            / np.linalg.norm(axes, axis=1, keepdims=True)
            * rng.uniform(0.05, np.pi / 2, (150, 1))
        )
        x0 = max([np.zeros(3), *axes], key=score)
        res = minimize(
            lambda x: -score(x),
            x0,
            method="Nelder-Mead",
            options={
                "initial_simplex": np.vstack([x0, x0 + np.diag([0.1] * 3)]),
                "xatol": 1e-3,
                "fatol": 1e-5,
                "maxfev": 300,
            },
        )
        after = -res.fun
        inl = [inliers(ev), inliers(bench.apply(move(res.x), ev))]
        gain = after > before + args.min_gain or inl[1] > inl[0] + 0.1
        keep = inl[1] >= inl[0] - 0.02 and after >= before and gain
        print(
            f"{g:34s} parent {parent[g] or '(main model)':22s} subtree {len(sub):2d} out {out:.2f} "
            f"IoU {before:.4f} -> {after:.4f} SfM {inl[0]:.2f} -> {inl[1]:.2f} "
            f"rot {np.degrees(np.linalg.norm(res.x)):5.1f} deg {'kept' if keep else 'dropped'}",
            flush=True,
        )
        if keep:
            m = move(res.x)
            for h in sub:
                pts[h] = bench.apply(m, pts[h])
                motion[h] = m @ motion[h]
                if h != g:
                    pivot[h] = bench.apply(m, pivot[h][None])[0]

    test_after = bench.silhouette_iou(np.vstack(list(pts.values())), test, masks, STEP)
    print(f"held-out IoU, global fit {test_before:.3f} -> part fit {test_after:.3f}")
    new = verts.copy()
    for g in group_names:
        new[gverts[g]] = bench.apply(motion[g], verts[gverts[g]])
    if args.save:
        np.savez(args.save, vertices=new, faces=faces)
    if not args.apply:
        return
    if test_after <= test_before:
        print("not applied: the part fit does not beat the global fit")
        return
    if not meta.get("gt_parts_fit"):
        np.savez(ref / "gt_mesh_global.npz", vertices=verts, faces=faces)
    np.savez(ref / "gt_mesh.npz", vertices=new, faces=faces)
    full = bench.silhouette_iou(bench.sample_surface(new, faces, 200_000)[0], meta["frames"], masks)
    meta.update(gt_mask_iou=full, gt_parts_fit=True)
    (ref / "scene.json").write_text(json.dumps(meta, indent=1))
    print(f"applied; mean silhouette IoU over all frames {full:.3f}")


def group_mask(names: list[str], face_label: np.ndarray, groups: list[str]) -> np.ndarray:
    """Faces of the submodels GROUPS and of the submodels nested in them."""
    ids = [i for i, n in enumerate(names) if any(n == p or n.startswith(p + "/") for p in groups)]
    return np.isin(face_label, ids)


def hinge(args: argparse.Namespace) -> None:
    """Every hinge angle's variant goes through benchmark.py's GT placement (upright ICP, then
    silhouette refinement); the variant with the highest silhouette IoU is written."""
    import open3d as o3d
    from scipy.spatial.transform import Rotation

    meta, masks = load_scene(args.scene)
    frames = meta["frames"]
    points = np.asarray(
        o3d.io.read_point_cloud(str(args.scene / "reference" / "points.ply")).points
    )
    cam_up = -np.mean([np.array(f["c2w"])[:3, 1] for f in frames], axis=0)
    m = o3d.io.read_triangle_mesh(str(args.model))
    mv, mf = np.asarray(m.vertices), np.asarray(m.triangles)
    lab = np.load(labels_path(args.model))
    names = [str(n) for n in lab["names"]]
    keep = ~group_mask(names, lab["face_label"], args.drop)
    fixed = group_mask(names, lab["face_label"], args.fixed)[keep]
    tris0 = mv[mf[keep]]
    pivot, axis = np.array(args.pivot), np.array(args.axis) / np.linalg.norm(args.axis)

    def variant(deg: float) -> np.ndarray:
        r = Rotation.from_rotvec(np.radians(deg) * axis).as_matrix()
        tris = tris0.copy()
        tris[~fixed] = (tris[~fixed] - pivot) @ r.T + pivot
        return tris

    def place(deg: float) -> float:
        tris = variant(deg)
        v, f = tris.reshape(-1, 3), np.arange(3 * len(tris)).reshape(-1, 3)
        pts = bench.sample_surface(v, f, 200_000, seed=4)[0]
        to_capture, _ = bench.register(points, pts, bench.upright_rotations(cam_up))
        to_capture = bench.refine_by_silhouettes(to_capture, pts[:40_000], frames, masks)
        return bench.silhouette_iou(bench.apply(to_capture, pts), frames, masks)

    lo, hi, step = args.angles
    results = {}
    for deg in np.arange(lo, hi + step / 2, step):
        results[float(deg)] = place(float(deg))
        print(f"{deg:+6.1f} deg: IoU {results[float(deg)]:.3f}", flush=True)
    best = max(results, key=lambda d: results[d])
    print(f"best {best:+.1f} deg, IoU {results[best]:.3f}")
    tris = variant(best)
    verts, faces = np.unique(np.round(tris.reshape(-1, 3), 4), axis=0, return_inverse=True)
    faces = faces.reshape(-1, 3)
    save_labels(args.out, lab["face_label"][keep], faces, names)
    write_ply(args.out, verts, faces)
    print(f"wrote {args.out}")


def drop(args: argparse.Namespace) -> None:
    import open3d as o3d

    ref = args.scene / "reference"
    meta = json.loads((ref / "scene.json").read_text())
    fits = ["gt_mesh.npz"] + (["gt_mesh_global.npz"] if meta.get("gt_parts_fit") else [])
    npz = {p: np.load(ref / p) for p in fits}
    model = Path(meta["gt_mesh"])
    lab = np.load(labels_path(model))
    mo = o3d.io.read_triangle_mesh(str(model))
    f = npz["gt_mesh.npz"]["faces"]
    same = [np.array_equal(a, f) for a in (*(d["faces"] for d in npz.values()), lab["faces"])]
    if not all(same + [np.array_equal(np.asarray(mo.triangles), f)]):
        raise SystemExit(
            f"{args.scene}: the GT, its fits and the labels of {model} differ in their faces"
        )
    names = [str(n) for n in lab["names"]]
    gone = group_mask(names, lab["face_label"], args.group)
    if args.faces:
        gone |= np.load(args.faces)
    if not gone.any():
        raise SystemExit("nothing to drop: pass --group or --faces")

    out = model.with_name(f"{args.stem}.ply")
    backup = args.backup or ref / "gt_backup" / model.stem  # the state this drop replaces
    if out.exists() or any((backup / p).exists() for p in (*fits, "scene.json")):
        raise SystemExit(f"{out} or a backup in {backup} exists; pick another NEW_STEM or --backup")
    backup.mkdir(parents=True, exist_ok=True)
    for p in (*fits, "scene.json"):
        shutil.copy2(ref / p, backup / p)
    used, new_faces = compact(f, ~gone, len(np.asarray(mo.vertices)))
    mesh_out = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.asarray(mo.vertices)[used]),
        o3d.utility.Vector3iVector(new_faces),
    )
    o3d.io.write_triangle_mesh(str(out), mesh_out)
    save_labels(out, lab["face_label"][~gone], new_faces, names)
    for p, d in npz.items():
        np.savez(ref / p, vertices=d["vertices"][used], faces=new_faces)
    meta["gt_mesh"] = str(out)
    (ref / "scene.json").write_text(json.dumps(meta, indent=1))
    print(
        f"{args.scene.name}: dropped {gone.sum()} of {len(f)} faces -> {out}; old files in {backup}"
    )


def overlay(args: argparse.Namespace) -> None:
    """Outlines: the GT silhouette (green) and the mask (red) on each photo, in one row. --diff:
    red where the mask has no GT (missing or misplaced), blue where the GT leaves the mask,
    cropped to the object, three photos per row."""
    import cv2

    ref = args.scene / "reference"
    meta = json.loads((ref / "scene.json").read_text())
    gt = np.load(args.gt or ref / "gt_mesh.npz")
    n = 1_500_000 if args.diff else 400_000
    pts = bench.sample_surface(gt["vertices"], gt["faces"], n)[0]
    frames = {f["name"]: f for f in meta["frames"]}
    held = meta["heldout"][:: max(1, len(meta["heldout"]) // args.n)][: args.n]
    tiles = []
    for name in held:
        fr = frames[name]
        img = cv2.imread(str(ref / "heldout" / f"{name}.png"), cv2.IMREAD_UNCHANGED)
        mask = img[..., 3] > 127
        uv, z = bench.project(pts, fr)
        u, v = np.floor(uv[z > 0]).astype(int).T
        ok = (u >= 0) & (u < fr["w"]) & (v >= 0) & (v < fr["h"])
        sil = np.zeros(mask.shape, np.uint8)
        sil[v[ok], u[ok]] = 1
        sil = cv2.morphologyEx(sil, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)) > 0
        print(f"{name}: IoU {(mask & sil).sum() / (mask | sil).sum():.3f}")
        if args.diff:
            rgb = (img[..., :3] * 0.5).astype(np.uint8)
            rgb[mask & ~sil] = (0, 0, 230)
            rgb[sil & ~mask] = (230, 80, 0)
            ys, xs = np.nonzero(mask | sil)
            rgb = rgb[max(0, ys.min() - 30) : ys.max() + 30, max(0, xs.min() - 30) : xs.max() + 30]
            tile = cv2.resize(rgb, (args.tile, int(args.tile * rgb.shape[0] / rgb.shape[1])))
            tiles.append(tile[: int(1.4 * args.tile)])
        else:
            rgb = np.ascontiguousarray(img[..., :3])
            for m, col in ((mask, (0, 0, 255)), (sil, (0, 255, 0))):
                cs, _ = cv2.findContours(
                    m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
                )
                cv2.drawContours(rgb, cs, -1, col, 3)
            s = args.tile / max(rgb.shape[:2])
            tiles.append(cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA))
    cols = 3 if args.diff else len(tiles)
    h = max(t.shape[0] for t in tiles)
    w = max(t.shape[1] for t in tiles)
    tiles += [np.zeros((h, w, 3), np.uint8)] * (-len(tiles) % cols)
    pad = [np.pad(t, ((0, h - t.shape[0]), (0, w - t.shape[1]), (0, 0))) for t in tiles]
    rows = [np.concatenate(pad[i : i + cols], axis=1) for i in range(0, len(pad), cols)]
    cv2.imwrite(str(args.out), np.concatenate(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


# --- CLI ------------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("mesh", help="flatten an LDraw model into a mesh in mm with submodel labels")
    p.set_defaults(run=mesh)
    p.add_argument("model", type=Path, help=".ldr or .mpd, e.g. exported from BrickLink Studio")
    p.add_argument("out", type=Path, help=".ply; labels go to <out>.labels.npz")
    p.add_argument(
        "--lib",
        type=Path,
        action="append",
        default=[],
        help="LDraw library root with parts/ and p/ (repeatable); default $LDRAWDIR",
    )
    p.add_argument(
        "--parts",
        type=Path,
        action="append",
        default=[],
        help="directory of extra .dat parts, e.g. a model's custom parts (repeatable)",
    )
    p = sub.add_parser("shell", help="drop the faces no ray from outside hits")
    p.set_defaults(run=shell)
    p.add_argument("inp", type=Path, help="mesh; its .labels.npz is carried over if present")
    p.add_argument("out", type=Path)
    p.add_argument("--dirs", type=int, default=162, help="ray directions over the sphere")
    p.add_argument("--step-mm", type=float, default=0.4, help="ray spacing")
    p = sub.add_parser("fit", help="re-pose the top-level submodels to the scene's masks")
    p.set_defaults(run=fit)
    p.add_argument("scene", type=Path)
    p.add_argument(
        "--min-out",
        type=float,
        default=0.03,
        help="fit a submodel only if more of its projected surface falls outside the masks",
    )
    p.add_argument(
        "--min-gain",
        type=float,
        default=0.002,
        help="IoU gain a move needs unless it gains 0.1 SfM support",
    )
    p.add_argument("--save", type=Path, help="write the re-posed GT to this .npz")
    p.add_argument(
        "--apply",
        action="store_true",
        help="replace reference/gt_mesh.npz if the held-out IoU improves",
    )
    p = sub.add_parser("hinge", help="fit one hinge angle of a model to a scene")
    p.set_defaults(run=hinge)
    p.add_argument("scene", type=Path, help="any scene of the capture; uses points, masks, cameras")
    p.add_argument("model", type=Path, help="mesh from `mesh` or `shell`, with its .labels.npz")
    p.add_argument("out", type=Path, help=".ply; labels go to <out>.labels.npz")
    p.add_argument("--fixed", nargs="+", required=True, help="submodels that stay; the rest turns")
    p.add_argument("--drop", nargs="*", default=[], help="submodels to leave out")
    p.add_argument("--pivot", nargs=3, type=float, required=True, help="model mm")
    p.add_argument("--axis", nargs=3, type=float, required=True)
    p.add_argument(
        "--angles",
        nargs=3,
        type=float,
        default=(-40, 40, 10),
        metavar=("FROM", "TO", "STEP"),
        help="degrees",
    )
    p = sub.add_parser("drop", help="drop faces from a scene's GT and its model")
    p.set_defaults(run=drop)
    p.add_argument("scene", type=Path)
    p.add_argument("stem", help="name of the new model, written next to the old one")
    p.add_argument("--group", nargs="+", default=[], help="submodels to drop, with their children")
    p.add_argument(
        "--faces", type=Path, help=".npy, True per face of reference/gt_mesh.npz to drop"
    )
    p.add_argument(
        "--backup",
        type=Path,
        help="where the replaced files go; default reference/gt_backup/<old mesh stem>",
    )
    p = sub.add_parser("overlay", help="GT silhouette against the masks on held-out photos")
    p.set_defaults(run=overlay)
    p.add_argument("scene", type=Path)
    p.add_argument("out", type=Path, help=".jpg")
    p.add_argument("--gt", type=Path, help="GT .npz in scene units; default reference/gt_mesh.npz")
    p.add_argument("-n", type=int, default=6, help="number of photos")
    p.add_argument("--tile", type=int, default=480, help="tile size in pixels")
    p.add_argument("--diff", action="store_true", help="colour the disagreement instead")
    args = parser.parse_args(argv)
    args.run(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
