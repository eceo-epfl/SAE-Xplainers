#!/bin/bash

export HYDRA_FULL_ERROR=1
export CUDA_VISIBLE_DEVICES=0

experiment="clim-proto-resample-adv-sampling"
batch_size=1

models=("skope" "skope_mid" "skope_high")
spatial_modes=("null" "attn_stats")

for model in "${models[@]}"; do
  for sm in "${spatial_modes[@]}"; do
    python src/train/train_post_multi_adapt_proto.py \
      --config-name=train_post_adapt_proto_clim \
      white_box=${model} \
      spatial_mode=${sm} \
      datamodule.batch_size=${batch_size} \
      logger=wandb \
      logger.wandb.name="${experiment}_${model}_${sm}_$(date +%Y%m%d-%H%M%S)"
  done
done
