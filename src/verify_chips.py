"""Montajes para verificar a ojo las detecciones de data/verification/to_review.csv.

Por fila: Sentinel-2 de GEE (Cloud Score+) del año 1 y 2 en color real y en SWIR-NIR-rojo, Landsat 8/9 del
año 1 y 2 (otro sensor) y Esri World Imagery actual (alta resolución, sin fecha). El contorno de la
detección se dibuja solo en un panel aparte para no tapar la imagen. La confianza no se muestra.

    python -m src.verify_chips --csv data/verification/to_review.csv --years 2022 2023
"""
from __future__ import annotations

import argparse
import io
import json
import math
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import ee
import matplotlib
import numpy as np
import pandas as pd
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HALF_M = 400
PX = 200
ESRI = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"


def s2(year, roi):
    cs = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
    col = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(roi).filterDate(f"{year}-06-01", f"{year}-10-01")
           .linkCollection(cs, ["cs_cdf"]).map(lambda i: i.updateMask(i.select("cs_cdf").gte(0.6))))
    return col.median().divide(1e4)


def landsat(year, roi):
    def prep(i):
        qa = i.select("QA_PIXEL")
        m = qa.bitwiseAnd(0b11111).eq(0)
        return i.select(["SR_B4", "SR_B5", "SR_B6"], ["red", "nir", "swir"]).multiply(2.75e-5).add(-0.2).updateMask(m)
    col = (ee.ImageCollection("LANDSAT/LC08/C02/T1_L2").merge(ee.ImageCollection("LANDSAT/LC09/C02/T1_L2"))
           .filterBounds(roi).filterDate(f"{year}-06-01", f"{year}-10-01").map(prep))
    return col.median()


def thumb(img, roi, bands, vmin, vmax) -> np.ndarray:
    url = img.visualize(bands=bands, min=vmin, max=vmax).getThumbURL({"region": roi, "dimensions": PX, "format": "png"})
    return np.array(Image.open(io.BytesIO(urllib.request.urlopen(url, timeout=120).read())).convert("RGB"))


def esri(lon, lat, z=17) -> np.ndarray:
    n = 2 ** z
    fx = (lon + 180) / 360 * n
    fy = (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n
    x0, y0 = int(fx) - 2, int(fy) - 2
    canvas = Image.new("RGB", (1280, 1280))
    for dx in range(5):
        for dy in range(5):
            req = urllib.request.Request(ESRI.format(z=z, x=x0 + dx, y=y0 + dy), headers={"User-Agent": "Mozilla/5.0"})
            canvas.paste(Image.open(io.BytesIO(urllib.request.urlopen(req, timeout=60).read())).convert("RGB"), (dx * 256, dy * 256))
    cx, cy = (fx - x0) * 256, (fy - y0) * 256
    m_px = 156543.03 * math.cos(math.radians(lat)) / n
    h = HALF_M / m_px
    return np.array(canvas.crop((int(cx - h), int(cy - h), int(cx + h), int(cy + h))))


def one(row, years, geoms, out: Path) -> str:
    p = out / f"{row.idx:03d}.png"
    if p.exists():
        return str(p)
    pt = ee.Geometry.Point([row.lon, row.lat])
    roi = pt.buffer(HALF_M).bounds()
    a, b = years
    panels = [
        (f"S2 {a} color", thumb(s2(a, roi), roi, ["B4", "B3", "B2"], 0, 0.12)),
        (f"S2 {b} color", thumb(s2(b, roi), roi, ["B4", "B3", "B2"], 0, 0.12)),
        (f"S2 {a} SWIR", thumb(s2(a, roi), roi, ["B12", "B8", "B4"], 0, 0.4)),
        (f"S2 {b} SWIR", thumb(s2(b, roi), roi, ["B12", "B8", "B4"], 0, 0.4)),
        (f"Landsat {a}", thumb(landsat(a, roi), roi, ["swir", "nir", "red"], 0, 0.4)),
        (f"Landsat {b}", thumb(landsat(b, roi), roi, ["swir", "nir", "red"], 0, 0.4)),
        ("Esri actual", esri(row.lon, row.lat)),
    ]
    fig, ax = plt.subplots(2, 4, figsize=(16, 8))
    for k, (t, im) in enumerate(panels):
        ax.flat[k].imshow(im, extent=(-HALF_M, HALF_M, -HALF_M, HALF_M))
        ax.flat[k].set_title(t)
    last = ax.flat[7]
    last.imshow(panels[1][1], extent=(-HALF_M, HALF_M, -HALF_M, HALF_M))
    g = geoms.get((row.zona, row.id))
    if g:
        kx = 111320 * math.cos(math.radians(row.lat))
        for ring in ([c[0] for c in g["coordinates"]] if g["type"] == "MultiPolygon" else [g["coordinates"][0]]):
            xy = np.array(ring)
            last.plot((xy[:, 0] - row.lon) * kx, (xy[:, 1] - row.lat) * 110574, color="yellow", lw=1.2)
    last.set_title("deteccion sobre S2 año 2")
    for x in ax.flat:
        x.set_xticks([]); x.set_yticks([])
    fig.suptitle(f"#{row.idx}  {HALF_M * 2} m de lado")
    fig.tight_layout()
    fig.savefig(p, dpi=70)
    plt.close(fig)
    return str(p)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--csv", default="data/verification/to_review.csv")
    ap.add_argument("--years", type=int, nargs=2, default=[2022, 2023])
    ap.add_argument("--out", default="data/verification/chips")
    ap.add_argument("--project", default="geeproject-510101")
    a = ap.parse_args()
    ee.Initialize(project=a.project)
    df = pd.read_csv(a.csv)
    df["idx"] = range(len(df))
    geoms = {}
    for z in df.zona.unique():
        for f in json.loads(Path(f"outputs/predictions/{z}/detecciones.geojson").read_text())["features"]:
            geoms[(z, f["properties"]["id"])] = f["geometry"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(6) as ex:
        for r in ex.map(lambda r: one(r, a.years, geoms, out), df.itertuples()):
            print(r, flush=True)


if __name__ == "__main__":
    main()
