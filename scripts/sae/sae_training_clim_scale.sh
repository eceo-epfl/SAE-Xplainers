#!/bin/bash

export HYDRA_FULL_ERROR=1
export CUDA_VISIBLE_DEVICES=0

max_epochs=60
experiment="scale-topk-climatenet-climax"
batch_size=1
penalty=0.01
resample_every_n_epochs=1
name_class="{0:background,1:TC,2:AR}"
sae="topk_scale"
sae_lr=5e-6

for target_shift in 0
do
  echo "Experiment with target_shift=${target_shift}"
  python src/train/train_sae.py --config-name=train_clim sae=${sae} \
  target_shift=${target_shift} sae_max_epochs=${max_epochs} sae_lr=${sae_lr} \
  sae.resample_every_n_epochs=${resample_every_n_epochs} sae.criterion_kwargs.penalty=${penalty} +sae.name_class="${name_class}" \
  datamodule.batch_size=${batch_size} logger=wandb \
  logger.wandb.name="${experiment}_shift_${target_shift}_$(date +%Y%m%d-%H%M%S)"
done
