#!/usr/bin/env bash
# shellcheck disable=SC2034  # Sourced; see object.sh for the preset variables.
# shellcheck source=/dev/null
source "$(dirname "${BASH_SOURCE[0]}")/object.sh"
PURPOSE="painted miniature on a round base: matt paint, 40,000 triangles, exact base, masks made for you"
EVIDENCE="Without a mask loss white filled gaps and formed a block under the base on 2 of 2 figures with a white backdrop; 12,000 triangles showed angular hair and helmets close up; the learned metalness (0.29 to 0.74) made paint shine"
MASK=rembg
CONFIG+=(--pipeline.model.fg-mask-loss-mult 0.01)
EXPORT=(--target-num-faces 40000 --matte --round-base)
