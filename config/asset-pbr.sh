#!/usr/bin/env bash
# shellcheck disable=SC2034  # Sourced; see object.sh for the preset variables.
# shellcheck source=/dev/null
source "$(dirname "${BASH_SOURCE[0]}")/object.sh"
PURPOSE="object with material maps for a textured asset: base colour, roughness, metallic and ambient occlusion"
EVIDENCE="PBR base colour beat the photo texture by 2.7 to 6.0 dB on 5 of 7 lit objects; the traced occlusion behind the AO map ties the figures and costs a glossy capture 0.007 F@0.1 mm, so only this preset turns it on"
CONFIG+=(
  --pipeline.model.sdf-field.appearance pbr
  --pipeline.model.pbr-occlusion True
)
