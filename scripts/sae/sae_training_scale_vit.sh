#!/bin/bash

export HYDRA_FULL_ERROR=1
export CUDA_VISIBLE_DEVICES=0

max_epochs=20
experiment="topk-seasfire-vit"
batch_size=64
input_shape=768
model="vit"
task_name="train-sae-vit"
output_act_dir="vit-2026-01-28_09-44-57"
model_path="train-vit/runs/2026-01-28_09-44-57/checkpoints/epoch_040.ckpt"
sae="topk_scale"

for target_shift in 1
do
  echo "Experiment with target_shift=${target_shift}"
  python src/train/train_sae.py model=${model} sae=${sae} task_name=${task_name} \
  input_shape=${input_shape} target_shift=${target_shift} sae_max_epochs=${max_epochs} \
  output_act_dir=${output_act_dir} model_path=${model_path} \
  datamodule.debug=${debug} datamodule.batch_size=${batch_size} logger=wandb \
  logger.wandb.name="${experiment}_shift_${target_shift}_$(date +%Y%m%d-%H%M%S)"
done
