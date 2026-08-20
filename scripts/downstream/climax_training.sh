#!/bin/bash

export HYDRA_FULL_ERROR=1
export CUDA_VISIBLE_DEVICES=0

max_epochs=50
warmup_epochs=5
experiment="climax_seasfire"
batch_size=32
accumulate_grad_batches=2
debug=False # Change debug to False if you want to run on the full dataset

for target_shift in 1
do
  echo "Experiment with target_shift=${target_shift}"
  python src/downstream/train.py target_shift=${target_shift} max_epochs=${max_epochs} warmup_epochs=${warmup_epochs}\
  datamodule.debug=${debug} datamodule.batch_size=${batch_size} trainer.accumulate_grad_batches=${accumulate_grad_batches} logger=wandb \
  logger.wandb.name="${experiment}_shift_${target_shift}_$(date +%Y%m%d-%H%M%S)"
done
