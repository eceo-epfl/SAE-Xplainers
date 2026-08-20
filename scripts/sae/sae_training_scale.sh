#!/bin/bash

export HYDRA_FULL_ERROR=1
export CUDA_VISIBLE_DEVICES=0

max_epochs=20
experiment="scale-topk-seasfire-climax"
batch_size=64
sae="topk_scale"
nb_concepts=4096
nb_k=4

for target_shift in 1
do
  echo "Experiment with target_shift=${target_shift}"
  python src/train/train_sae.py sae=${sae} target_shift=${target_shift} sae_max_epochs=${max_epochs} \
  nb_concepts=${nb_concepts} nb_k=${nb_k} \
  datamodule.debug=${debug} datamodule.batch_size=${batch_size} logger=wandb \
  logger.wandb.name="${experiment}_shift_${target_shift}_$(date +%Y%m%d-%H%M%S)"
done
