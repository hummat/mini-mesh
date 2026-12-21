#!/usr/bin/env bash
DEFAULTS=(
  --trainer.mixed-precision True
  --trainer.steps-per-eval-batch 5000
  --trainer.steps-per-eval-image 5000
  --trainer.steps-per-save 20000
  --optimizers.fields.optimizer.weight-decay 0.01
  --optimizers.field-background.optimizer.weight-decay 0.01
  --pipeline.model.auto-near-far-plane True
  --pipeline.model.background-model mlp
  --pipeline.model.sdf-field.inside-outside False
  --pipeline.model.sdf-field.hash-smoothstep True
  --pipeline.model.sdf-field.bias 0.1
  --pipeline.model.sdf-field.beta-init 0.3
  --pipeline.model.sdf-field.use-appearance-embedding True
  --pipeline.model.use-average-appearance-embedding True
  --pipeline.model.sdf-field.appearance-embedding-dim 16
  --vis tensorboard
  --viewer.ip-address "0.0.0.0"
)

NERF_DEFAULTS=(
  --vis tensorboard
  --viewer.websocket-host "0.0.0.0"
)

SPLAT_DEFAULTS=(
  --vis tensorboard
  --viewer.websocket-host "0.0.0.0"
)

DATA_DEFAULTS=(
  --downscale-factor 1
  --scale-factor 2.5
  --center-method focus
  --orientation-method vertical
  --auto-scale-poses median
  --train-split-fraction 0.95
  # --use-all-train-images True
)

NS_DATA_DEFAULTS=(
  --downscale-factor 1
  --scale-factor 1
  --center-method focus
  --orientation-method vertical
  --auto-scale-poses True
  --train-split-fraction 0.95
  # --use-all-train-images True
)

EXPORT_DEFAULTS=(
  --use-average-appearance-embedding True
)
