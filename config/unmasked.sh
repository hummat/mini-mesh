#!/usr/bin/env bash
# shellcheck disable=SC2034  # Sourced; see object.sh for the preset variables.
PURPOSE="Surface of a capture without masks, background and all"
EVIDENCE="neus-facto with radiance colour for 20k steps, mini-mesh's default up to 0.7; on two scenes the hash-grid NeuS with MoGe-3 normals gave a better shape, but its region was placed by hand (#74); PBR colour never ran without masks"
MODEL=neus-facto
MASKS=
STEPS=20000
SCHEDULE=(
  --pipeline.model.anneal-end 3/4
  --optimizers.fields.scheduler.max-steps 1
  --optimizers.field-background.scheduler.max-steps 1
  --optimizers.proposal-networks.scheduler.max-steps 1
)
PROCESS=()
CONFIG=(
  --optimizers.fields.optimizer.lr 0.01
  --optimizers.fields.scheduler.warm-up-end 500
  --optimizers.field-background.optimizer.lr 0.01
  --optimizers.field-background.scheduler.warm-up-end 500
  --pipeline.model.eval-num-rays-per-chunk 4096
  --pipeline.datamanager.train-num-rays-per-batch 4096
  --pipeline.datamanager.eval-num-rays-per-batch 4096
)
EXPORT=()
