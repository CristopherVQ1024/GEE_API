#!/usr/bin/env bash
# mascaras del conjunto fotointerpretado, entrena v9 desde v7c y evalua contra todos los tests
set -u
cd "$(dirname "$0")/.."
P=.venv-gpu/bin/python
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
tag=${1:-v9}
echo "===== $(date +%F\ %T) mascaras y metadata $tag"
$P -m src.mdd_foto masks --name mddfoto --out data/processed/patches_metadata_v9_tmp.csv && trap "rm -f data/processed/patches_metadata_v9_tmp.csv" EXIT || exit 1
$P -m src.mdd_foto masks --name mddfoto23 --base data/processed/patches_metadata_v9_tmp.csv --out data/processed/patches_metadata_v9.csv || exit 1
train() {
  t=$1; meta=$2
  if [ "$(ls outputs/$t/checkpoints/*.pt 2>/dev/null | wc -l)" -ne 5 ]; then
    echo "===== $(date +%T) entrenar $t con $meta"
    $P -m src.train --augment --pos_weight 5 --init_ckpt outputs/v7c/checkpoints --mdd_frac 0.7 --lr 2e-5 --epochs 40 \
      --metadata $meta --in_channels 15 --tag $t >> outputs/logs/train_$t.log 2>&1 || { echo "FALLO train $t"; return 1; }
  fi
  echo "===== $(date +%T) evaluar $t"
  $P -m src.evaluate_deter --ckpt outputs/$t/checkpoints --tag $t > outputs/logs/deter_eval_$t.log 2>&1 || echo "FALLO deter_eval $t"
  $P -m src.evaluate_patch_level --ckpt outputs/$t/checkpoints --tag $t --metadata data/processed/patches_metadata_v3.csv > outputs/logs/patch_eval_$t.log 2>&1 || echo "FALLO patch_eval $t"
}
train $tag data/processed/patches_metadata_v9.csv
train ${tag}ctl data/processed/patches_metadata_v4.csv
$P -m src.compare_models v7c $tag ${tag}ctl
for n in mddfoto23 mddfoto; do
  if [ -f data/$n/labels_usuario.csv ]; then
    $P -m src.mdd_foto eval --name $n --split test --solo_usuario --ckpt outputs/v7c/checkpoints outputs/$tag/checkpoints outputs/${tag}ctl/checkpoints
  fi
done
echo "===== fin $(date +%T)"
