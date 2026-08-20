#!/bin/bash

export HYDRA_FULL_ERROR=1
export CUDA_VISIBLE_DEVICES=0

max_epochs=50
warmup_epochs=5
experiment="climax_climatenet"
batch_size=1
accumulate_grad_batches=8

for target_shift in 0
do
  echo "Experiment with target_shift=${target_shift}"
  python src/downstream/train.py --config-name=train_model_clim \
  target_shift=${target_shift} max_epochs=${max_epochs} warmup_epochs=${warmup_epochs}\
  datamodule.batch_size=${batch_size} trainer.accumulate_grad_batches=${accumulate_grad_batches} logger=wandb \
  logger.wandb.name="${experiment}_shift_${target_shift}_$(date +%Y%m%d-%H%M%S)"
done