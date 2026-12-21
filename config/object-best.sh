#!/usr/bin/env bash
# shellcheck disable=SC2034  # Sourced; see object.sh for the preset variables.
# shellcheck source=/dev/null
source "$(dirname "${BASH_SOURCE[0]}")/object.sh"
PURPOSE="object at twice the steps, for the final mesh"
EVIDENCE="20k against 10k steps: F@0.1 mm +0.017 and F@0.05 mm +0.031 on average, better in 4 of 4 runs (two figures, two seeds); more rays per step instead gained less (+0.011, +0.020)"
STEPS=20000
