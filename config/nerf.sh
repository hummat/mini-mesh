#!/usr/bin/env bash
# shellcheck disable=SC2034  # Sourced; see object.sh for the preset variables.
PURPOSE="A neural radiance field (NeRF) with a video along the camera path; for the best picture take splat"
EVIDENCE="Teapot, held-out photos after alignment and colour fit: 27.9 dB / LPIPS 0.167 against splat's 34.6 / 0.110, trained 4 times faster (683 against 2774 s)"
MODEL=nerfacto
MASKS=
STEPS=30000
SCHEDULE=()
PROCESS=()
CONFIG=()
# A video along the photos' path. A mesh only if asked (--method poisson): it came out as shards on a room.
EXPORT=(--method video)
