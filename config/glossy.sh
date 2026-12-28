#!/usr/bin/env bash
# shellcheck disable=SC2034  # Sourced; see object.sh for the preset variables.
# shellcheck source=/dev/null
source "$(dirname "${BASH_SOURCE[0]}")/object.sh"
PURPOSE="object for glossy or partly metallic surfaces with blown highlights"
EVIDENCE="Ignoring pixels clipped at 0.98 tied on the one capture with blown highlights (-0.001 / +0.001 F@0.1 / F@0.05 mm) and targets the highlights no colour model can match; the reflective colour head lost on a helmet, brass goblets and a lit steel thermos (F@0.1 mm 0.79 to 0.41 on the thermos), so the PBR head stays"
CONFIG+=(--pipeline.model.rgb-clip-level 0.98)
