#!/bin/bash

export HYDRA_FULL_ERROR=1
export CUDA_VISIBLE_DEVICES=0

rules_csv_name=(
  "train-rules/low_nospa_seasfire_rules_scale_topk.csv"
  "train-rules/low_seasfire_rules_scale_topk.csv"
  "train-rules/low_mid_nospa_seasfire_rules_scale_topk.csv"
  "train-rules/low_mid_seasfire_rules_scale_topk.csv"
  "train-rules/high_nospa_seasfire_rules_scale_topk.csv"
  "train-rules/final_seasfire_rules_scale_topk.csv"
  )
logs=("TRAIN-absorption-seas-low-nospa" "TRAIN-absorption-seas-low"
"TRAIN-absorption-clim-seas-nospa" "TRAIN-absorption-seas-mid"
"TRAIN-absorption-seas-high-nospa" "TRAIN-absorption-seas-final")


for i in "${!rules_csv[@]}"; do
    python src/absorption/train_score.py \
      --config-name=absorption \
      rules_csv_name=${rules_csv[$i]} \
      output_name=${logs[$i]}
done
