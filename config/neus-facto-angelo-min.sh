#!/usr/bin/env bash
# Target: ~15 minute run on ~12 GB GPUs
CONFIG=(
  --trainer.max-num-iterations 10001
  --trainer.steps-per-eval-batch 1000
  --trainer.steps-per-eval-image 1000
  --trainer.steps-per-save 5000
  --pipeline.datamanager.train-num-rays-per-batch 1024
  --pipeline.datamanager.eval-num-rays-per-batch 1024
  --pipeline.model.eval-num-rays-per-chunk 1024

  --pipeline.model.steps-per-level 500
  --pipeline.model.curvature-loss-warmup-steps 500
  --pipeline.model.beta-anneal-max-num-iters 10000
  --pipeline.model.anneal-end 5000

  # Optimizers / schedulers (multi-step: milestones set the decay, max-steps is ignored)
  --optimizers.fields.optimizer.lr 0.01
  --optimizers.fields.scheduler.warm-up-end 500
  --optimizers.fields.scheduler.milestones 6000 8000
  --optimizers.field-background.optimizer.lr 0.01
  --optimizers.field-background.scheduler.warm-up-end 500
  --optimizers.field-background.scheduler.milestones 6000 8000
  --optimizers.proposal-networks.scheduler.max-steps 10000
)

