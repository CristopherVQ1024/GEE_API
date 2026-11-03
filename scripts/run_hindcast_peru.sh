#!/bin/bash
# predicciones hindcast 2022 a 2023 en Peru, una zona a la vez
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
while read -r i lon lat; do
  name=hindcast_peru_2022_2023_$i
  [ -f outputs/predictions/$name/resumen.json ] && { echo "$name ya existe"; continue; }
  echo "== $name $(date +%T)"
  .venv-gpu/bin/python -m src.predict_area --lon $lon --lat $lat --size_km 5 --years 2022 2023 --name $name || echo "FALLO $name"
done <<ZONAS
1 -70.6501 -12.9983
2 -69.0908 -11.8338
3 -69.1727 -11.7540
4 -71.1519 -12.5078
5 -69.6224 -12.7589
6 -72.0787 -11.7696
ZONAS
echo "== fin $(date +%T)"
