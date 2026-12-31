"""No preset or command selects a model for non-commercial use by itself (scripts/licences.py)."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import create  # noqa: E402
from licences import NON_COMMERCIAL  # noqa: E402
from presets import OVERRIDES, load_presets  # noqa: E402


def test_only_the_preset_that_says_so_selects_a_non_commercial_model() -> None:
    assert not [o["flag"] for o in OVERRIDES if o.get("default") in NON_COMMERCIAL]
    presets = {preset["name"]: preset for preset in load_presets()}
    selected = {
        (name, o["default"])
        for name, preset in presets.items()
        for o in preset["overrides"]
        if o.get("default") in NON_COMMERCIAL or (o["name"] == "enlarge" and o["default"] != "off")
    }
    assert selected == {("miniature-best", "moge3"), ("miniature-best", "auto")}
    assert "Not for commercial use" in presets["miniature-best"]["help"]
    # What the app offers says so where the user picks it.
    for override in OVERRIDES:
        for choice in set(override.get("choices", ())) & set(NON_COMMERCIAL):
            assert choice in override["help"]


def test_commands_choose_a_non_commercial_model_only_where_known(tmp_path: Path) -> None:
    parse = create.parser().parse_args
    defaults = {parse(["model", "x"]).backend, parse(["new", "x", "a.png"]).mask}
    # Pixal3D runs only after `create.py install` has shown its terms and got a yes.
    assert defaults & set(NON_COMMERCIAL) == {"pixal3d"}

    (tmp_path / "images").mkdir()
    hloc = tmp_path / "bin" / "hloc"
    hloc.parent.mkdir()
    hloc.write_text("#!/bin/sh\n", encoding="utf-8")
    hloc.chmod(0o755)
    run = subprocess.run(
        ["bash", str(SCRIPTS / "dl_sfm.sh"), str(tmp_path / "images"), "--overwrite"],
        env=os.environ | {"PATH": f"{hloc.parent}{os.pathsep}{os.environ['PATH']}"},
        capture_output=True,
        text=True,
    )
    # HLoc's default feature and matcher: a swap changes the poses, so it is the owner's decision.
    assert re.findall(r"^\[WARN\]: ([\w+-]+):", run.stderr, re.M) == [
        "superpoint_aachen",
        "superglue",
    ], run.stderr
