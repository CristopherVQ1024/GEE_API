#!/usr/bin/env bash
# espera a deter-train2023 y luego arma mddneg y el radar de ambos
set -u
P=.venv-gpu/bin/python
while systemctl --user is-active --quiet deter-train2023; do sleep 60; done
echo "===== $(date +%F\ %T) mddneg build"
$P -W ignore -m src.mdd_neg_dataset build --name mddneg --n_blocks 24 --workers 2
$P -W ignore -m src.mdd_neg_dataset labels --name mddneg
echo "===== $(date +%T) radar train2023 y mddneg"
$P -m src.s1_features --images data/deter/train2023/images --meta data/deter/train2023/metadata.csv
$P -m src.s1_features --images data/mddneg/images --meta data/mddneg/metadata.csv
echo "===== fin $(date +%T)"
