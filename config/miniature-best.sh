#!/usr/bin/env bash
# shellcheck disable=SC2034  # Sourced; see object.sh for the preset variables.
# shellcheck source=/dev/null
source "$(dirname "${BASH_SOURCE[0]}")/miniature.sh"
PURPOSE="painted miniature for close-ups: small photos enlarged, MoGe-3 normals, 30k steps, 100,000 triangles (non-commercial)"
EVIDENCE="At 30k steps enlarging lowered the surface error by 0.62, 0.50 and 0.31 degrees (two figures, three runs) and MoGe-3 by another 0.34 and 0.12 (one run each); at 10k steps enlarging gained nothing"
STEPS=30000
ENLARGE=auto
NORMAL_PRIOR=moge3
EXPORT=(--target-num-faces 100000 --matte --round-base --photo-detail --num-pixels-per-side 4096)
