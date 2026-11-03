"""Prueba retrospectiva (hindcast) contra alertas DETER de años que el modelo no vio.

Idea: tomar un par de años anterior al entrenamiento (el modelo se entrenó con 2023→2024 y 2024→2025),
predecir con predict_area sobre sitios donde DETER (INPE) registró tala selectiva (CS_DESORDENADO /
CS_GEOMETRICO) en ese periodo y comparar las detecciones con los polígonos DETER.

Límites que hay que declarar: DETER solo cubre la Amazonía legal brasileña (no Perú); su polígono mínimo
es ~3 ha, así que no ve la tala pequeña que el modelo sí puede marcar; por eso "detección sin alerta
DETER" NO es necesariamente falsa alarma (revisarla con verify_detections.py).

    # 1) listar sitios candidatos y los comandos a correr
    python -m src.hindcast_deter sites --years 2022 2023 --n 6
    # 2) correr los comandos impresos (predict_area, ~2 min cada uno), luego:
    python -m src.hindcast_deter score --years 2022 2023 --pred outputs/predictions/hindcast_2022_2023_*
"""
from __future__ import annotations

import argparse
import warnings
import csv
import glob
import json
import math
from collections import defaultdict
from pathlib import Path

warnings.filterwarnings("ignore", category=DeprecationWarning)
DETER = Path("data/deter/raw/deter_cs_2022plus.geojson")
MIN_DETER_HA = 3.0
BUFFER_M = 30.0


def window(years: list[int]) -> tuple[str, str]:
    """Eventos que caen entre las dos temporadas secas (jun–sep) del par."""
    return f"{years[0]}-10-01", f"{years[1]}-08-31"


def _centroid(geom: dict) -> tuple[float, float]:
    pts = [p for poly in geom["coordinates"] for p in poly[0]]
    return sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)


def used_locations() -> list[tuple[float, float]]:
    out = []
    files = glob.glob("data/deter/*/metadata.csv") + glob.glob("data/processed/patches_metadata*.csv")
    for p in files:
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                try:
                    out.append((float(r["lon_center"]), float(r["lat_center"])))
                except (KeyError, ValueError):
                    pass
    return out


def sites(a) -> None:
    lo, hi = window(a.years)
    feats = json.loads(DETER.read_text())["features"]
    used = used_locations()
    cells = defaultdict(list)
    for f in feats:
        p = f["properties"]
        if not (lo <= p["view_date"] <= hi):
            continue
        lon, lat = _centroid(f["geometry"])
        if min((math.hypot((lon - u) * 108, (lat - v) * 111) for u, v in used), default=1e9) < a.min_km:
            continue
        cells[(round(lon / 0.045), round(lat / 0.045))].append((lon, lat, p))
    ranked = []
    for v in cells.values():
        km2 = sum(x[2]["areamunkm"] for x in v)
        desord = sum(x[2]["classname"] == "CS_DESORDENADO" for x in v) / len(v)
        if a.min_km2 <= km2 <= a.max_km2:
            ranked.append((desord * len(v), sum(x[0] for x in v) / len(v), sum(x[1] for x in v) / len(v), len(v), km2, v[0][2]["uf"]))
    ranked.sort(reverse=True)
    chosen = []
    for r in ranked:
        if all(math.hypot((r[1] - c[1]) * 108, (r[2] - c[2]) * 111) > 12 for c in chosen):
            chosen.append(r)
        if len(chosen) == a.n:
            break
    print(f"# Sitios DETER {lo}..{hi}, a más de {a.min_km:.0f} km de cualquier parche usado ({len(used)} parches)")
    for i, (_, lon, lat, n, km2, uf) in enumerate(chosen, 1):
        print(f"# {i}: {uf}  {n} polígonos, {km2:.1f} km²")
        print(f"python -m src.predict_area --lon {lon:.4f} --lat {lat:.4f} --size_km 5 --years {a.years[0]} {a.years[1]} "
              f"--name hindcast_{a.years[0]}_{a.years[1]}_{i}")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p, den = k / n, 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return c - h, c + h


def score(a) -> None:
    from pyproj import Transformer
    from shapely.geometry import box, shape
    from shapely.ops import transform, unary_union

    lo, hi = window(a.years)
    ref = Path(a.ref)
    deter = [(shape(f["geometry"]), f["properties"]) for f in json.loads(ref.read_text())["features"]
             if lo <= str(f["properties"][a.date_prop])[:10] <= hi]
    min_ha = a.min_ha
    tot = dict(n_det=0, hit_det=0, area=0.0, area_hit=0.0, n_pred=0, pred_con_alerta=0, ha_sin_alerta=0.0, km2=0.0)
    paths = sorted({p for pat in a.pred for p in glob.glob(pat)})
    for d in paths:
        d = Path(d)
        res = json.loads((d / "resumen.json").read_text())
        lon0, lat0 = res["centro"]
        side = res["lado_km"] * 1000
        epsg = (32700 if lat0 < 0 else 32600) + int((lon0 + 180) // 6) + 1
        to_m = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True).transform
        cx, cy = to_m(lon0, lat0)
        tile = box(cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2)
        gt = [transform(to_m, g).intersection(tile) for g, _ in deter]
        gt = [g for g in gt if not g.is_empty and g.area / 1e4 >= min_ha]
        confs = {"alta", "media"} | ({"baja"} if a.incluir_baja else set())
        feats = [f for f in json.loads((d / "detecciones.geojson").read_text())["features"]
                 if f["properties"].get("confianza") in confs]
        pred = [transform(to_m, shape(f["geometry"])) for f in feats]
        pbuf = [p.buffer(BUFFER_M) for p in pred]
        union_pred = unary_union(pbuf) if pbuf else None
        gtbuf = unary_union([g.buffer(BUFFER_M) for g in gt]) if gt else None
        n_hit = sum(1 for g in gt if union_pred is not None and g.intersects(union_pred))
        area = sum(g.area for g in gt) / 1e4
        area_hit = sum(g.intersection(union_pred).area for g in gt) / 1e4 if union_pred is not None else 0.0
        con = sum(1 for p in pred if gtbuf is not None and p.intersects(gtbuf))
        sin = sum(p.difference(gtbuf).area for p in pred) / 1e4 if gtbuf is not None else sum(p.area for p in pred) / 1e4
        print(f"{d.name}: DETER {len(gt)} polígonos ({area:.1f} ha), con detección {n_hit}; "
              f"detecciones {len(pred)}, tocan alerta {con}, ha sin alerta {sin:.2f}")
        for k, v in dict(n_det=len(gt), hit_det=n_hit, area=area, area_hit=area_hit, n_pred=len(pred),
                         pred_con_alerta=con, ha_sin_alerta=sin, km2=(side / 1000) ** 2).items():
            tot[k] += v
    if not tot["n_det"] and not tot["n_pred"]:
        raise SystemExit("Sin polígonos DETER ni detecciones en las zonas indicadas")
    lo_, hi_ = wilson(tot["hit_det"], tot["n_det"])
    print("\n=== Total ===")
    print(f"Recall de polígonos DETER: {tot['hit_det']}/{tot['n_det']} = {tot['hit_det']/max(tot['n_det'],1):.2f} "
          f"(IC95 {lo_:.2f}–{hi_:.2f})")
    print(f"Área DETER cubierta: {tot['area_hit']:.1f}/{tot['area']:.1f} ha")
    print(f"Detecciones que tocan una alerta DETER: {tot['pred_con_alerta']}/{tot['n_pred']} "
          f"(el resto NO es necesariamente falsa: DETER no ve < 3 ha)")
    print(f"Ha detectadas sin alerta: {tot['ha_sin_alerta']:.1f} en {tot['km2']:.0f} km² = "
          f"{tot['ha_sin_alerta']/max(tot['km2'],1e-9):.2f} ha/km²")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sites")
    s.add_argument("--years", type=int, nargs=2, default=[2022, 2023])
    s.add_argument("--n", type=int, default=6)
    s.add_argument("--min_km", type=float, default=10, help="distancia mínima a parches ya usados")
    s.add_argument("--min_km2", type=float, default=0.3, help="área DETER mínima en la celda")
    s.add_argument("--max_km2", type=float, default=2.5, help="evita celdas dominadas por un claro grande")
    s.set_defaults(fn=sites)
    r = sub.add_parser("score")
    r.add_argument("--years", type=int, nargs=2, default=[2022, 2023])
    r.add_argument("--pred", nargs="+", required=True, help="carpetas outputs/predictions/<zona> (admite comodines)")
    r.add_argument("--incluir_baja", action="store_true")
    r.add_argument("--ref", default=str(DETER),
                   help="GeoJSON de referencia (por defecto DETER). Para Perú: alertas RADD exportadas con scripts/colab_export_radd_peru.py")
    r.add_argument("--date_prop", default="view_date", help="propiedad con la fecha ISO (RADD exportado: 'fecha')")
    r.add_argument("--min_ha", type=float, default=MIN_DETER_HA, help="área mínima de un polígono de referencia (DETER 3 ha; RADD ~0,3 ha)")
    r.set_defaults(fn=score)
    a = ap.parse_args()
    a.fn(a)
