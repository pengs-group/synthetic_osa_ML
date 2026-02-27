#!/usr/bin/env bash
set -euo pipefail

SCRIPT=./synthesizer/sdv_ctgan_gaussian_pipeline.py
INPUT=./data/OSA_UKB_variables_baseline.csv
TARGET=osabaseline

# Plan: epochs grid and repeats (seeds)
EPOCHS_GRID="1000,2000"
SEEDS=(6 7 8 9 10)

# Tuning objective and synthetic generation settings
METRIC=pr_auc
SYN_N=50000
CASE_FRAC=0.20
MAX_TRIES=800

# GPUs to rotate over
GPUS=(0 1 2 3)
MAX_JOBS=4

job_count=0
for seed in "${SEEDS[@]}"; do
  gpu="${GPUS[$((job_count % ${#GPUS[@]}))]}"
  out_dir="ctgan_epgrid_seed${seed}_gpu${gpu}"

  echo "[RUN] seed=${seed} gpu=${gpu} out=${out_dir}"

  CUDA_VISIBLE_DEVICES="${gpu}" \
  python "${SCRIPT}" \
    --input_csv "${INPUT}" \
    --target "${TARGET}" \
    --out_dir "${out_dir}" \
    --synth CTGAN \
    --tune_epochs \
    --epochs_grid "${EPOCHS_GRID}" \
    --metric "${METRIC}" \
    --syn_n "${SYN_N}" \
    --case_frac "${CASE_FRAC}" \
    --max_tries_per_batch "${MAX_TRIES}" \
    --seed "${seed}" \
    --save_splits \
    > "${out_dir}.log" 2>&1 &

  job_count=$((job_count + 1))

  # throttle to MAX_JOBS concurrent runs
  if (( job_count % MAX_JOBS == 0 )); then
    wait
  fi
done

wait
echo "[DONE] All runs finished."
