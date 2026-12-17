#!/usr/bin/env bash
# Target: ~5-6 minute run on ~12 GB GPUs
CONFIG=(
  --trainer.max-num-iterations 5001
  --trainer.steps-per-eval-batch 1000
  --trainer.steps-per-eval-image 1000
  --trainer.steps-per-save 5000

  --pipeline.datamanager.train-num-rays-per-batch 2048
  --pipeline.datamanager.eval-num-rays-per-batch 2048
  --pipeline.model.eval-num-rays-per-chunk 2048
  --pipeline.model.sdf-field.use-grid-feature True

  # Progressive hash encoding (quick ramp-up, like neus2-short)
  --pipeline.model.steps-per-level 200
  --pipeline.model.curvature-loss-warmup-steps 500
  --pipeline.model.anneal-end 2500

  # Optimizers / schedulers (multi-step: milestones set the decay, max-steps is ignored)
  --optimizers.fields.optimizer.lr 0.01
  --optimizers.fields.scheduler.warm-up-end 500
  --optimizers.fields.scheduler.milestones 3000 4000
  --optimizers.field-background.optimizer.lr 0.01
  --optimizers.field-background.scheduler.warm-up-end 500
  --optimizers.field-background.scheduler.milestones 3000 4000
  --pipeline.datamanager.camera-optimizer.scheduler.max-steps 3000

  # Downscale images for faster preview (routed to dataparser)
  --downscale-factor 2
)
