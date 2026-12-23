#!/usr/bin/env bash
# shellcheck disable=SC2034  # Sourced; see object.sh for the preset variables.
# shellcheck source=/dev/null
source "$(dirname "${BASH_SOURCE[0]}")/object.sh"
PURPOSE="object at half the steps, to check masks, poses and framing before a full run"
EVIDENCE="5k steps reached F@0.1 mm 0.874 against 0.894 at 10k on a rendered figure; smaller photos would not train faster, so the preview keeps every pixel. Extracting at half the mesh resolution and texture size took 189 instead of 466 s on a real scan and looked the same"
STEPS=5000
EXPORT=(--resolution 512 --num-pixels-per-side 1024)
