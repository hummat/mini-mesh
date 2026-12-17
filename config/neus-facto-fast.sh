#!/usr/bin/env bash
# neus-facto-short on a 10k schedule.
# Target: ~20-25 minute run on ~12 GB GPUs (19-26 minutes on an RTX 4070, against 38-40 for neus-facto-short)
CONFIG=(
  --trainer.max-num-iterations 10001
  --trainer.steps-per-eval-batch 500
  --trainer.steps-per-eval-image 2500
  --trainer.steps-per-save 2000
  --pipeline.model.anneal-end 5000
  --optimizers.fields.optimizer.lr 0.01
  --optimizers.fields.scheduler.max-steps 10000
  --optimizers.fields.scheduler.warm-up-end 500
  --optimizers.field-background.optimizer.lr 0.01
  --optimizers.field-background.scheduler.max-steps 10000
  --optimizers.field-background.scheduler.warm-up-end 500
  --pipeline.model.proposal-warmup 200
  # VRAM-friendly defaults for ~12 GB GPUs; higher values are possible on 24 GB+
  --pipeline.model.eval-num-rays-per-chunk 4096
  --pipeline.datamanager.train-num-rays-per-batch 4096
  --pipeline.datamanager.eval-num-rays-per-batch 4096
  --optimizers.proposal-networks.scheduler.max-steps 10000
  --pipeline.datamanager.camera-optimizer.optimizer.lr 1e-4
  --pipeline.datamanager.camera-optimizer.scheduler.lr-final 1e-5
  --pipeline.datamanager.camera-optimizer.scheduler.max-steps 5000
)
