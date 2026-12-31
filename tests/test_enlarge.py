"""process --enlarge (scripts/enlarge.py) on made-up photos, with plain resizing for the model."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from tests.test_rerun import REPO, Dataset

sys.path.insert(0, str(REPO / "scripts"))
import enlarge  # noqa: E402


def resize() -> enlarge.Upscale:
    def upscale(film: np.ndarray, keep: slice) -> np.ndarray:
        h, w = film.shape[1:3]
        return np.stack([np.asarray(Image.fromarray(f).resize((2 * w, 2 * h))) for f in film[keep]])

    return upscale


def camera(angle: float) -> list[list[float]]:
    """A camera on a ring of radius 2 that looks at the origin, as in transforms.json."""
    back = np.array([np.cos(angle), 0.0, np.sin(angle)])
    right = np.cross([0.0, 1.0, 0.0], back)
    matrix = np.eye(4)
    matrix[:3, :] = np.column_stack([right, np.cross(back, right), back, 2 * back])
    return matrix.tolist()


def photos(root: Path, size: int, box: int, count: int = 4) -> Path:
    """A masked dataset of COUNT photos SIZE pixels square whose object is a BOX pixels square."""
    (root / "images").mkdir(parents=True)
    frames = []
    for i in range(count):
        image = Image.new("RGBA", (size, size), (90, 40, 10 * i, 0))
        image.paste((200, 100, 10 * i, 255), (2, 2, 2 + box, 2 + box))
        image.save(root / "images" / f"{i}.png")
        frames.append(
            {"file_path": f"images/{i}.png", "transform_matrix": camera(2 * np.pi * i / count)}
        )
    meta = {"w": size, "h": size, "fl_x": 20.0, "fl_y": 21.0, "cx": size / 2, "cy": size / 2}
    path = root / "transforms.json"
    path.write_text(json.dumps(meta | {"fg_mask_from_alpha": True, "frames": frames}))
    return path


def size_of(path: Path) -> tuple[int, int]:
    with Image.open(path) as image:
        return image.size


def test_photos_masks_and_cameras_double_together(tmp_path: Path) -> None:
    transforms = photos(tmp_path, 16, 8)
    meta = json.loads(transforms.read_text())
    # One frame with its own camera, as process --crop-factor auto writes them, and one left out.
    meta["frames"][0] |= {"cx": 5.0, "cy": 6.0}
    (tmp_path / "transforms.all.json").write_text(json.dumps(meta))
    meta["frames"] = meta["frames"][:3]
    transforms.write_text(json.dumps(meta))
    for factor in (2, 4, 8):
        (tmp_path / f"images_{factor}").mkdir()
        for i in range(4):
            with Image.open(tmp_path / "images" / f"{i}.png") as image:
                small = image.resize((16 // factor, 16 // factor))
                small.save(tmp_path / f"images_{factor}" / f"{i}.png")
    with Image.open(tmp_path / "images" / "0.png") as image:
        original = np.asarray(image).copy()

    assert enlarge.enlarge(transforms, "on", resize)

    new = json.loads(transforms.read_text())
    assert [new[k] for k in ("w", "h", "fl_x", "fl_y", "cx", "cy")] == [32, 32, 40, 42, 16, 16]
    assert (new["frames"][0]["cx"], new["frames"][0]["cy"]) == (10, 12)
    assert json.loads((tmp_path / "transforms.all.json").read_text())["w"] == 32
    for i in range(4):
        assert size_of(tmp_path / "images" / f"{i}.png") == (32, 32)
        for factor in (2, 4, 8):
            assert size_of(tmp_path / f"images_{factor}" / f"{i}.png") == (32 // factor,) * 2
    with Image.open(tmp_path / "images_2" / "0.png") as half:
        np.testing.assert_array_equal(np.asarray(half), original)
    with Image.open(tmp_path / "images" / "0.png") as big:
        alpha = np.asarray(big.getchannel("A"))
    assert set(np.unique(alpha)) == {0, 255}
    assert Image.fromarray(alpha).getbbox() == (4, 4, 20, 20)
    assert not list(tmp_path.glob(".enlarge*"))


def test_auto_enlarges_only_small_objects(tmp_path: Path) -> None:
    large = photos(tmp_path / "large", 820, 800)
    before = large.read_text()

    assert not enlarge.enlarge(large, "auto", lambda: pytest.fail("the model was loaded"))
    assert large.read_text() == before
    assert size_of(large.parent / "images" / "0.png") == (820, 820)

    small = photos(tmp_path / "small", 820, 300)
    assert enlarge.enlarge(small, "auto", resize)
    assert size_of(small.parent / "images" / "0.png") == (1640, 1640)


def test_photos_are_not_enlarged_twice(tmp_path: Path) -> None:
    transforms = photos(tmp_path, 16, 8)
    assert enlarge.enlarge(transforms, "on", resize)
    once = transforms.read_text()

    assert not enlarge.enlarge(transforms, "on", resize)

    assert transforms.read_text() == once
    assert size_of(tmp_path / "images" / "0.png") == (32, 32)


# Like sdf-process-data: the masked photos in images/ and a camera for each.
PROCESS = """#!/usr/bin/env python3
import json, shutil, sys
from pathlib import Path

args = sys.argv
data, out = (Path(args[args.index(name) + 1]) for name in ("--data", "--output_dir"))
shutil.rmtree(out / "images", ignore_errors=True)
shutil.copytree(data, out / "images", ignore=shutil.ignore_patterns(".mini-mesh"))
camera = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 2], [0, 0, 0, 1]]
frames = [
    {"file_path": f"images/{p.name}", "transform_matrix": camera}
    for p in sorted((out / "images").iterdir())
]
(out / "transforms.json").write_text(json.dumps({"w": 16, "frames": frames}))
"""

# enlarge.py with plain resizing for the model.
ENLARGE = f"""import sys
sys.path[:0] = [{str(REPO)!r}, {str(REPO / "scripts")!r}]
import enlarge
from tests.test_enlarge import resize
sys.exit(enlarge.main(sys.argv[2:], resize))
"""


@pytest.mark.slow
def test_run_enlarges_once_and_off_brings_the_photos_back(tmp_path: Path) -> None:
    data = Dataset(tmp_path)
    bin_dir = data.log.with_name("bin")
    (bin_dir / "sdf-process-data").write_text(PROCESS, encoding="utf-8")
    fake = tmp_path / "enlarge_stub.py"
    fake.write_text(ENLARGE, encoding="utf-8")
    python = bin_dir / "python3"
    real = shutil.which("python3")
    python.write_text(
        python.read_text(encoding="utf-8").replace(
            "#!/usr/bin/env bash\n",
            f'#!/usr/bin/env bash\n[[ $1 != *enlarge.py ]] || exec "{sys.executable or real}" '
            f'"{fake}" "$@"\n',
        ),
        encoding="utf-8",
    )
    command = "process --mask rembg train --skip export --skip"
    photo, record = data.path / "images" / "0.png", data.path / "mini_mesh_process.json"

    data.done(f"process --enlarge on {command}")
    assert size_of(photo) == (32, 32)
    assert json.loads((data.path / "transforms.json").read_text())["w"] == 32

    data.done(f"process --enlarge on {command}")
    assert size_of(photo) == (32, 32)

    # Processing that is made again keeps the setting.
    data.done(f"sfm --overwrite {command}")
    assert size_of(photo) == (32, 32)

    data.done(f"process --overwrite --enlarge off {command}")
    assert size_of(photo) == (16, 16)
    assert json.loads((data.path / "transforms.json").read_text())["w"] == 16
    assert json.loads(record.read_text())["enlarge"] == "off"

    # The preset enlarges by itself, and keeps an "off" when its data has to be made again.
    best = "train --preset miniature-best --skip export --skip"
    data.done(f"process --overwrite {best}")
    assert size_of(photo) == (32, 32)
    data.done(f"process --overwrite --enlarge off {best}")
    data.done(f"sfm --overwrite {best}")
    assert size_of(photo) == (16, 16)
