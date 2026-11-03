#!/usr/bin/env bash
# espera los datos de v8 y luego entrena v8a v8b v8c, evalua y predice en las zonas de prueba
set -u
cd "$(dirname "$0")/.."
P=.venv-gpu/bin/python
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
while systemctl --user is-active --quiet v8-data || systemctl --user is-active --quiet deter-train2023; do sleep 120; done

echo "===== $(date +%F\ %T) etiquetas train2023 y metadata v8"
[ -d data/deter/train2023/labels_v4 ] || $P -m src.deter_labels --data data/deter/train2023
$P -m src.build_v8_metadata

train() {
  tag=$1; shift
  [ "$(ls outputs/$tag/checkpoints/*.pt 2>/dev/null | wc -l)" -eq 5 ] && { echo "$tag ya entrenado"; return; }
  echo "===== $(date +%T) entrenar $tag"
  $P -m src.train --augment --pos_weight 5 --init_ckpt outputs/v7c/checkpoints --mdd_frac 0.7 --lr 2e-5 --epochs 40 --tag $tag "$@" >> outputs/logs/train_$tag.log 2>&1 || { echo "FALLO train $tag"; return 1; }
  $P -m src.evaluate_deter --ckpt outputs/$tag/checkpoints --tag $tag > outputs/logs/deter_eval_$tag.log 2>&1 || echo "FALLO deter_eval $tag"
  $P -m src.evaluate_patch_level --ckpt outputs/$tag/checkpoints --tag $tag --metadata data/processed/patches_metadata_v3.csv > outputs/logs/patch_eval_$tag.log 2>&1 || echo "FALLO patch_eval $tag"
}
train v8a --metadata data/processed/patches_metadata_v8.csv --in_channels 20
train v8b --metadata data/processed/patches_metadata_v8.csv --in_channels 15
train v8c --metadata data/processed/patches_metadata_v4.csv --in_channels 20

predict() {
  name=$1; shift
  [ -f outputs/predictions/$name/resumen.json ] && { echo "$name ya existe"; return; }
  echo "== $name $(date +%T)"
  $P -m src.predict_area --ckpt outputs/v8a/checkpoints --name $name "$@" || echo "FALLO $name"
}
while read -r i lon lat; do
  predict hindcast_v8a_2022_2023_$i --lon $lon --lat $lat --size_km 5 --years 2022 2023
done <<ZONAS
1 -70.6501 -12.9983
2 -69.0908 -11.8338
3 -69.1727 -11.7540
4 -71.1519 -12.5078
5 -69.6224 -12.7589
6 -72.0787 -11.7696
ZONAS
predict v8a_control_tahuamanu --lon -69.811819 --lat -10.98687 --size_km 2.56 --years 2024 2025
predict v8a_zona_m69p89_m12p82 --lon -69.8947 --lat -12.8232 --size_km 5.12 --years 2024 2025
predict v8a_huepetuhe_mineria --lon -70.52 --lat -12.99 --size_km 5.12 --years 2024 2025
predict v8a_prueba_tambopata --lon -69.35 --lat -12.75 --size_km 5.12 --years 2024 2025
predict v8a_manu_intacto --lon -71.7 --lat -11.9 --size_km 5.12 --years 2024 2025
echo "===== fin $(date +%F\ %T)"
