#!/usr/bin/env bash
# Target: ~50–60 minute run on ~12 GB GPUs
CONFIG=(
  --trainer.max-num-iterations 10001
  --trainer.steps-per-eval-batch 500
  --trainer.steps-per-eval-image 500
  --trainer.steps-per-save 2000
  --pipeline.datamanager.train-num-rays-per-batch 4096
  --pipeline.datamanager.eval-num-rays-per-batch 4096
  --pipeline.model.eval-num-rays-per-chunk 4096
  # BakedSDF paper/configs use no separate background model; keep that behavior here.
  --pipeline.model.background-model none
  --pipeline.model.beta-anneal-max-num-iters 10000
  --optimizers.fields.scheduler.max-steps 10000
  --optimizers.field-background.scheduler.max-steps 10000
  --optimizers.proposal-networks.scheduler.max-steps 10000
  --pipeline.datamanager.camera-optimizer.optimizer.lr 1e-4
  --pipeline.datamanager.camera-optimizer.scheduler.lr-final 1e-5
  --pipeline.datamanager.camera-optimizer.scheduler.max-steps 5000
)
