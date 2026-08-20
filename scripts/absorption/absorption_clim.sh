#!/bin/bash
# Schedule execution of many runs
# Run from root folder with: bash scripts/schedule.sh

export HYDRA_FULL_ERROR=1
export CUDA_VISIBLE_DEVICES=0

rules_csv=("train-rules/low_nospa_climatenet_rules_scale_topk.csv"
  "train-rules/low_climatenet_rules_scale_topk.csv"
  "train-rules/low_mid_nospa_climatenet_rules_scale_topk.csv"
  "train-rules/low_mid_climatenet_rules_scale_topk.csv"
  "train-rules/high_nospa_climatenet_rules_scale_topk.csv"
  "train-rules/final_climatenet_rules_scale_topk.csv"
  )
logs=("TRAIN-absorption-clim-low-nospa" "TRAIN-absorption-clim-low" "TRAIN-absorption-clim-mid-nospa" "TRAIN-absorption-clim-mid" "TRAIN-absorption-clim-high-nospa" "TRAIN-absorption-clim-final")

for i in "${!rules_csv[@]}"; do
    python src/absorption/train_score.py \
      --config-name=absorption_clim \
      rules_csv_name=${rules_csv[$i]} \
      output_name=${logs[$i]}
done
