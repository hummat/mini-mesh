#!/usr/bin/env bash
# shellcheck disable=SC2034  # Sourced; see object.sh for the preset variables.
# shellcheck source=/dev/null
source "$(dirname "${BASH_SOURCE[0]}")/object.sh"
PURPOSE="object at half the steps, to check masks, poses and framing before a full run"
EVIDENCE="5k steps reached F@0.1 mm 0.874 against 0.894 at 10k on a rendered figure; half the input resolution costs more (-0.051), so the preview keeps every pixel"
STEPS=5000
