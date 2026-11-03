"""Pegar en una celda de Colab (con Earth Engine ya iniciado y Drive montado).

Elige 6 zonas de 5 km en Madre de Dios (Perú) FUERA de las dos zonas de entrenamiento/prueba, con bosque
y alertas RADD (radar Sentinel-1, sensor distinto del óptico que usa el modelo) entre las temporadas
secas 2022 y 2023, y guarda esas alertas como GeoJSON para src/hindcast_deter.py --ref.

NO está probado contra Earth Engine (escrito sin acceso a EE): si falla, pegar el error en el hilo.
Salida: /content/drive/MyDrive/radd_peru_ref_2022_2023.geojson y los comandos de predict_area impresos.
"""
import datetime as dt
import json
import math
import os

import ee

YB, YA = 2022, 2023
N_TILES, N_RANDOM, SEED = 6, 300, 7
TILE_M = 5120
ALERT_MIN_CONF = 3          # igual que radd_min_conf del notebook v2
OUT = os.environ.get("RADD_OUT", f"/content/drive/MyDrive/radd_peru_ref_{YB}_{YA}.geojson")
if os.environ.get("EE_PROJECT"):
    ee.Initialize(project=os.environ["EE_PROJECT"])

mdd = (ee.FeatureCollection("FAO/GAUL/2015/level1")
       .filter(ee.Filter.eq("ADM0_NAME", "Peru")).filter(ee.Filter.eq("ADM1_NAME", "Madre de Dios")).geometry())
# Zonas ya usadas (bbox de bands.json) con 0,1° de margen
usadas = [ee.Geometry.Rectangle(b).buffer(10000) for b in (
    [-70.3094, -13.1824, -69.7411, -12.7173], [-69.871, -11.1611, -69.5892, -10.9289])]
region = mdd
for u in usadas:
    region = region.difference(u, 100)

radd_all = ee.ImageCollection("projects/radar-wur/raddalert/v1")
radd = ee.Image(radd_all.filter(ee.Filter.stringContains("layer", "alert")).filterBounds(mdd)
                .sort("system:time_end", False).first())
d0, d1 = (YB % 100) * 1000 + 274, (YA % 100) * 1000 + 243       # 1-oct YB .. 31-ago YA, formato YYDDD
ev = radd.select("Alert").gte(ALERT_MIN_CONF).And(radd.select("Date").gte(d0)).And(radd.select("Date").lte(d1)).unmask(0).rename("ev")
forest = ee.Image("UMD/hansen/global_forest_change_2025_v1_13").select("treecover2000").gte(30).rename("forest")

pts = ee.FeatureCollection.randomPoints(region, N_RANDOM, SEED)
tiles = pts.map(lambda f: ee.Feature(f.geometry().buffer(TILE_M / 2).bounds()).set("c", f.geometry().coordinates()))
stats = ev.addBands(forest).reduceRegions(tiles, ee.Reducer.mean(), 30)
rows = [(x["properties"]["ev"], x["properties"]["forest"], x["properties"]["c"]) for x in stats.getInfo()["features"]]
# fracción de alerta entre 0,3 % y 12 % del cuadro, bosque > 85 %
ok = [r for r in rows if 0.003 <= r[0] <= 0.12 and r[1] >= 0.85]
ok.sort(key=lambda r: -r[0])
chosen = []
for ev_f, fr, (lon, lat) in ok:
    if all(math.hypot((lon - c[0]) * 108, (lat - c[1]) * 111) > 12 for c in chosen):
        chosen.append((lon, lat))
    if len(chosen) == N_TILES:
        break
print(f"{len(ok)} cuadros candidatos; elegidos {len(chosen)}")

feats = []
for i, (lon, lat) in enumerate(chosen, 1):
    tile = ee.Geometry.Point([lon, lat]).buffer(TILE_M / 2).bounds()
    vec = ev.selfMask().reduceToVectors(geometry=tile, scale=10, maxPixels=int(1e9), eightConnected=True,
                                        geometryType="polygon", bestEffort=True)
    vec = vec.map(lambda f: f.set("ha", f.geometry().area(1).divide(1e4))).filter(ee.Filter.gte("ha", 0.2))
    vec = ee.Image(radd.select("Date")).reduceRegions(vec, ee.Reducer.median(), 10)
    for f in vec.getInfo()["features"]:
        yyddd = int(f["properties"]["median"])
        fecha = dt.date(2000 + yyddd // 1000, 1, 1) + dt.timedelta(days=yyddd % 1000 - 1)
        f["properties"] = {"fecha": fecha.isoformat(), "ha": f["properties"]["ha"], "tile": i}
        feats.append(f)
    print(f"python -m src.predict_area --lon {lon:.4f} --lat {lat:.4f} --size_km 5 --years {YB} {YA} "
          f"--name hindcast_peru_{YB}_{YA}_{i}")
json.dump({"type": "FeatureCollection", "features": feats}, open(OUT, "w"))
print(f"{len(feats)} polígonos RADD guardados en {OUT}")
