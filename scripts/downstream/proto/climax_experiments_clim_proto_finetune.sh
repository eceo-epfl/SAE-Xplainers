#!/bin/bash

export HYDRA_FULL_ERROR=1
export CUDA_VISIBLE_DEVICES=0

max_epochs=10
warmup_epochs=0
experiment="proto-climax-climatenet-train"
batch_size=1
accumulate_grad_batches=8
push_prototypes=True
proto_path="train-climax-climatenet-proto/runs/2026-05-09_22-53-55/checkpoints/epoch_008.ckpt"
ckpt_path=null
training_phase=2

for target_shift in 0
do
  echo "Experiment with target_shift=${target_shift}"
  python src/proto/train.py --config-name=train_model_clim_proto \
  target_shift=${target_shift} max_epochs=${max_epochs} warmup_epochs=${warmup_epochs} \
  push_prototypes=${push_prototypes} model.training_phase=${training_phase} proto_path=${proto_path} ckpt_path=${ckpt_path} \
  datamodule.batch_size=${batch_size} trainer.accumulate_grad_batches=${accumulate_grad_batches} logger=wandb \
  logger.wandb.name="${experiment}_shift_${target_shift}_$(date +%Y%m%d-%H%M%S)"
done
