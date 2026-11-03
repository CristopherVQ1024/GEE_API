"""Línea base sin red: marcar los píxeles con dNDFI más negativo, con la misma área que marcó el modelo.

Para cada zona de predict_area se rasteriza lo que el modelo detectó (alta+media) y se marca la misma
cantidad de píxeles con la regla dNDFI. Ambos se comparan contra la referencia (RADD o DETER):
recall de polígonos (tocado por algún píxel marcado a menos de 30 m) y fracción del área marcada que
cae sobre una alerta.

    python -m src.baseline_dndfi --ref data/ref/radd_peru_ref_2022_2023.geojson --date_prop fecha \
        --years 2022 2023 --min_ha 0.3 --pred "outputs/predictions/hindcast_peru_2022_2023_*"
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.features import rasterize
from scipy import ndimage as ndi
from shapely.geometry import shape
from shapely.ops import transform

from src.hindcast_deter import BUFFER_M, wilson, window

BUFFER_PX = int(round(BUFFER_M / 10))


def zone_masks(d: Path, ref, a):
    from pyproj import Transformer

    with rasterio.open(d / "features.tif") as src:
        names = list(src.descriptions)
        dndfi = src.read(names.index("dNDFI") + 1)
        tf, crs, shp = src.transform, src.crs, (src.height, src.width)
    to_m = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform
    confs = {"alta", "media"}
    dets = [transform(to_m, shape(f["geometry"])) for f in json.loads((d / "detecciones.geojson").read_text())["features"]
            if f["properties"]["confianza"] in confs and f["properties"].get("calidad") != "no_evaluable"]
    model = rasterize([(g, 1) for g in dets], out_shape=shp, transform=tf, dtype="uint8").astype(bool) if dets else np.zeros(shp, bool)
    valid = np.isfinite(dndfi)
    n = int(model.sum())
    base = {}
    for tag, score in (("dNDFI", -dndfi), ("dNDFI_3x3", -ndi.uniform_filter(np.nan_to_num(dndfi, nan=0.0), 3))):
        s = np.where(valid, score, -np.inf).ravel()
        m = np.zeros(s.size, bool)
        if n:
            m[np.argpartition(-s, n - 1)[:n]] = True
        base[tag] = m.reshape(shp)
    polys = []
    for g in ref:
        gm = transform(to_m, g)
        if gm.area / 1e4 < a.min_ha:
            continue
        r = rasterize([(gm, 1)], out_shape=shp, transform=tf, dtype="uint8").astype(bool)
        if r.any():
            polys.append(r)
    return {"modelo": model, **base}, polys


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--date_prop", default="fecha")
    ap.add_argument("--years", type=int, nargs=2, default=[2022, 2023])
    ap.add_argument("--min_ha", type=float, default=0.3)
    ap.add_argument("--pred", nargs="+", required=True)
    a = ap.parse_args()

    lo, hi = window(a.years)
    ref = [shape(f["geometry"]) for f in json.loads(Path(a.ref).read_text())["features"]
           if lo <= str(f["properties"][a.date_prop])[:10] <= hi]
    tot: dict[str, dict] = {}
    for d in sorted({p for pat in a.pred for p in glob.glob(pat)}):
        masks, polys = zone_masks(Path(d), ref, a)
        refmask = np.zeros_like(masks["modelo"])
        for p in polys:
            refmask |= p
        refbuf = ndi.binary_dilation(refmask, iterations=BUFFER_PX)
        line = [Path(d).name, f"{len(polys)} pol"]
        for k, m in masks.items():
            mb = ndi.binary_dilation(m, iterations=BUFFER_PX) if m.any() else m
            hit = sum(bool((p & mb).any()) for p in polys)
            t = tot.setdefault(k, dict(hit=0, n=0, px=0, px_on=0))
            t["hit"] += hit
            t["n"] += len(polys)
            t["px"] += int(m.sum())
            t["px_on"] += int((m & refbuf).sum())
            line.append(f"{k} {hit}/{len(polys)}")
        print("  ".join(line) + f"  (área marcada {masks['modelo'].sum() / 100:.1f} ha)")
    print("\n=== Total (misma área marcada por todos) ===")
    for k, t in tot.items():
        l, h = wilson(t["hit"], t["n"])
        print(f"{k:>10}: recall {t['hit']}/{t['n']} = {t['hit'] / max(t['n'], 1):.2f} (IC95 {l:.2f}–{h:.2f}); "
              f"área marcada sobre alerta {t['px_on'] / max(t['px'], 1):.2f} ({t['px'] / 100:.1f} ha)")


if __name__ == "__main__":
    main()
