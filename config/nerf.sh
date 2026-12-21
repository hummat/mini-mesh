#!/usr/bin/env bash
# shellcheck disable=SC2034  # Sourced; see object.sh for the preset variables.
PURPOSE="NeRF for flythrough renders and a Poisson mesh of the whole scene"
EVIDENCE="Not measured here: nerfacto as Nerfstudio ships it, with predicted normals for the Poisson export"
MODEL=nerfacto
MASKS=
STEPS=30000
SCHEDULE=(
  --optimizers.fields.scheduler.max-steps 1
  --optimizers.proposal-networks.scheduler.max-steps 1
)
PROCESS=()
CONFIG=(
  --pipeline.model.predict-normals True
  --pipeline.model.use-average-appearance-embedding True
)
EXPORT=()
