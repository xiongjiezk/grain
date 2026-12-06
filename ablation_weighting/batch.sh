set -e
for seed in 42; do
  for mode in uniform static dynamic gumbel; do
    CUDA_VISIBLE_DEVICES=0,1,2 bash ablation_weighting/run_train.sh \
      "ablation_weighting/configs/${mode}.yaml" --seed "$seed"
  done
done