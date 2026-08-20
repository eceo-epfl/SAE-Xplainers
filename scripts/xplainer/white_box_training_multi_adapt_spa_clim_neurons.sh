#!/bin/bash

export HYDRA_FULL_ERROR=1
export CUDA_VISIBLE_DEVICES=0

experiment="clim-resample-skope-neurons-adv-sampling"
batch_size=1
percentile=0.99
output_sae_dir="clim-neuron-baseline-climax-2026-01-09_15-45-05"

models=("skope" "skope_mid" "skope_high")
spatial_modes=("null" "attn_stats")

for model in "${models[@]}"; do
  for sm in "${spatial_modes[@]}"; do
    python src/train/train_post_multi_adapt.py \
      --config-name=train_post_adapt_clim \
      ~sae \
      white_box=${model} \
      spatial_mode=${sm} \
      datamodule.batch_size=${batch_size} \
      +percentile=${percentile} \
      output_sae_dir=${output_sae_dir} \
      input_shape=null \
      nb_k=null \
      sae_lr=null \
      sae_batch_size=null \
      sae_min_epochs=null \
      sae_max_epochs=null \
      sae_ckpt_path=null \
      use_class_init=null \
      logger=wandb \
      logger.wandb.name="${experiment}_${model}_${sm}_$(date +%Y%m%d-%H%M%S)"
  done
done