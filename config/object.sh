#!/usr/bin/env bash
# shellcheck disable=SC2034  # A preset is sourced by run.sh and train.sh, which read these variables.
# Preset variables: PURPOSE and EVIDENCE (one line each, listed by run.sh --list-presets), MODEL (the
# method), MASKS (required or empty), MASK (optional: how process masks the photos when process --mask
# is not given), STEPS (training steps; train --steps overrides), SCHEDULE (option
# and fraction pairs: each schedule end at that fraction of the steps, at most CAP when written
# FRACTION:CAP), HULL_PHOTOS (up to this many masked photos the surface starts from their visual hull
# instead of a sphere, and so does neus-grid when all photos are one low ring; empty for never), ENLARGE and
# NORMAL_PRIOR (optional: process --enlarge and train --normal-prior when they are not given; run.sh names their
# licences at the start), PROCESS, CONFIG and EXPORT (arguments for the process stage, the trainer and the export).
PURPOSE="Geometry and colour of a masked object filmed all round"
EVIDENCE="Photo crops with their background and no mask loss against masked photos, F@0.1 mm: +0.032, +0.054 and +0.010 (within seed noise) on three rendered figures, -0.025 on a glossy capture; no inner shell where neus-facto builds one (steel thermos chamfer 0.03 against 0.38 mm)"
MODEL=neus-grid
MASKS=required
STEPS=10000
SCHEDULE=(
  --pipeline.model.anneal-end 1/2:5000
  --optimizers.fields.scheduler.max-steps 1
  --optimizers.field-background.scheduler.max-steps 1
)
HULL_PHOTOS=20
PROCESS=(--crop-factor auto)
CONFIG=(--pipeline.model.background photo)
EXPORT=()
