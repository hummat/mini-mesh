#!/usr/bin/env bash
# shellcheck disable=SC2034  # Sourced; see object.sh for the preset variables.
# shellcheck source=/dev/null
source "$(dirname "${BASH_SOURCE[0]}")/splat.sh"
PURPOSE="splat for a web page: antialiased, capped at 250k Gaussians, exported as SOG as well"
EVIDENCE="One 224k-Gaussian export took 55.6 MB as PLY and 2.6 MB as SOG; antialiased training renders right only in viewers that compensate for it (Spark, Brush, PlayCanvas with antiAlias)"
CONFIG+=(
  --pipeline.model.rasterize-mode antialiased
  --pipeline.model.max-gs-num 250000
  --pipeline.model.densify-grad-thresh 0.0008
)
EXPORT+=(--sog)
