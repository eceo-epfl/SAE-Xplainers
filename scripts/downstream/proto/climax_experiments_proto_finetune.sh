#!/bin/bash

export HYDRA_FULL_ERROR=1
export CUDA_VISIBLE_DEVICES=0

max_epochs=10
warmup_epochs=0
experiment="proto-climax-train-finetune"
batch_size=32
accumulate_grad_batches=2
debug=False # Change debug to False if you want to run on the full dataset
push_prototypes=True
proto_path="train-climax-proto/runs/2026-05-10_09-42-49/checkpoints/epoch_009.ckpt"
ckpt_path=null
training_phase=2

for target_shift in 1
do
  echo "Experiment with target_shift=${target_shift}"
  python src/proto/train.py target_shift=${target_shift} max_epochs=${max_epochs} warmup_epochs=${warmup_epochs}\
  push_prototypes=${push_prototypes} model.training_phase=${training_phase} proto_path=${proto_path} ckpt_path=${ckpt_path} \
  datamodule.debug=${debug} datamodule.batch_size=${batch_size} trainer.accumulate_grad_batches=${accumulate_grad_batches} logger=wandb \
  logger.wandb.name="${experiment}_shift_${target_shift}_$(date +%Y%m%d-%H%M%S)"
done
