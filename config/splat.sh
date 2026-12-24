#!/usr/bin/env bash
# shellcheck disable=SC2034  # Sourced; see object.sh for the preset variables.
PURPOSE="Gaussian splats for view synthesis, as a portable PLY any splat viewer renders"
EVIDENCE="splatfacto-mcmc beat default densification on both scenes tried (LPIPS 0.184 against 0.197, 0.036 against 0.037); 30k against 10k steps bought 0.105 LPIPS on a cluttered scene, 100k nothing more"
MODEL=splatfacto-mcmc
MASKS=
STEPS=30000
SCHEDULE=(
  --pipeline.model.stop-split-at 5/6
  --optimizers.means.scheduler.max-steps 1
  --optimizers.calibration_warp.scheduler.max-steps 1
)
PROCESS=()
CONFIG=(
  --pipeline.model.use-calibration-warp True
)
EXPORT=()
