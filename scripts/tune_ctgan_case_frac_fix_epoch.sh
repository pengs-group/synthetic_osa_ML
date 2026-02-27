for cf in 0.05 0.10 0.20 0.50; do
  for seed in 1 2 3 4 5; do
    gpu=$(( (seed-1) % 4 ))
    out=ctgan_ep500_casefrac_${cf}_seed${seed}_gpu${gpu}

    CUDA_VISIBLE_DEVICES=${gpu} python ./synthesizer/sdv_ctgan_gaussian_pipeline.py \
      --input_csv ./data/OSA_UKB_variables_baseline.csv \
      --target osabaseline \
      --out_dir ${out} \
      --synth CTGAN \
      --synth_params '{"epochs": 500}' \
      --metric pr_auc \
      --syn_n 50000 \
      --case_frac ${cf} \
      --max_tries_per_batch 800 \
      --seed ${seed} \
      --save_splits \
      > ${out}.log 2>&1 &
  done
  wait
done
