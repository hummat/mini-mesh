#!/usr/bin/env python3
"""Selectable models and priors that do not allow commercial use, and the warning for choosing one.

The scripts run `licences.py NAME...` where a choice takes effect; names that are not listed print
nothing. None of them may be a default, save in the preset miniature-best, which run.sh announces at
the start (tests/test_licences.py). docs/licences.md lists the licence of every optional model.
"""

from __future__ import annotations

import sys

_SUPERPOINT = "SuperPoint is licensed for non-commercial research only"
_SUPERGLUE = "SuperGlue is licensed for non-commercial research only"

# The value of the option that selects it: why.
NON_COMMERCIAL = {
    # sfm --method, and dl_sfm.sh --hloc_feature and --hloc_matcher
    "vggsfm": "VGGSfM's code and weights are CC BY-NC 4.0, for non-commercial use only",
    "superpoint_aachen": _SUPERPOINT,
    "superpoint_max": _SUPERPOINT,
    "superpoint_inloc": _SUPERPOINT,
    "superglue": _SUPERGLUE,
    "superglue-fast": _SUPERGLUE,
    "r2d2": "R2D2 is CC BY-NC-SA 3.0, for non-commercial use only",
    # train --normal-prior
    "moge3": "MoGe-3's weights are CC BY-NC-SA 4.0, for non-commercial use only",
    "metric3d": "Metric3D's weights state no licence, so nothing grants commercial use",
    # export --delight
    "idarb": "IDArb's weights state no licence, so nothing grants commercial use",
    # process --enlarge
    "psrt": "PSRT's code and weights state no licence, so nothing grants commercial use",
    # create.py model --backend
    "pixal3d": "Pixal3D bakes its textures with nvdiffrast, which is for non-commercial use only",
}


def warn(*names: str) -> None:
    """Log one line for each of NAMES that does not allow commercial use."""
    for name in names:
        if reason := NON_COMMERCIAL.get(name):
            print(f"[WARN]: {name}: {reason}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    warn(*sys.argv[1:])
