"""Bandas Sentinel-1 (GEE, COPERNICUS/S1_GRD, IW, dB) alineadas a la grilla de cada parche.

Temporada seca jun–sep de cada año, como la composición óptica de src/s2_local:
  VV_t1, VH_t1   mediana del año después
  dVV, dVH       mediana después menos mediana antes
  VH_p10_anom    percentil 10 de VH del año después (3x3 por escena) menos la mediana VH del año antes;
                 capta caídas pasajeras que la mediana borra

Se guarda en una carpeta hermana `<images>_s1/<patch_id>.tif` con la misma grilla.

    python -m src.s1_features --images data/processed/images --years 2024 2025
    python -m src.s1_features --images data/deter/train2025/images --meta data/deter/train2025/metadata.csv
"""
from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import ee
import numpy as np
import pandas as pd
import rasterio

S1_BANDS = ["VV_t1", "VH_t1", "dVV", "dVH", "VH_p10_anom"]
SEASON = ("06-01", "09-30")


def init(project: str | None = None) -> None:
    ee.Initialize(project=project or os.environ.get("EE_PROJECT", "geeproject-510101"),
                  opt_url="https://earthengine-highvolume.googleapis.com")


def _season(year: int, region):
    return (ee.ImageCollection("COPERNICUS/S1_GRD").filterBounds(region)
            .filterDate(f"{year}-{SEASON[0]}", f"{year}-{SEASON[1]}")
            .filter(ee.Filter.eq("instrumentMode", "IW"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
            .select(["VV", "VH"]))


def s1_image(year0: int, year1: int, region) -> ee.Image:
    c0, c1 = _season(year0, region), _season(year1, region)
    m0, m1 = c0.median(), c1.median()
    p10 = c1.select("VH").map(lambda i: i.focal_mean(1, "square")).reduce(ee.Reducer.percentile([10]))
    return ee.Image.cat([
        m1.select("VV"), m1.select("VH"),
        m1.select("VV").subtract(m0.select("VV")), m1.select("VH").subtract(m0.select("VH")),
        p10.subtract(m0.select("VH")),
    ]).rename(S1_BANDS).toFloat()


def fetch(crs: str, transform, width: int, height: int, year0: int, year1: int, retries: int = 4) -> np.ndarray:
    from pyproj import Transformer
    x0, y1 = transform.c, transform.f
    tr = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    lons, lats = tr.transform([x0, x0 + 10 * width], [y1 - 10 * height, y1])
    region = ee.Geometry.Rectangle([min(lons), min(lats), max(lons), max(lats)])
    req = {"expression": s1_image(year0, year1, region), "fileFormat": "NUMPY_NDARRAY",
           "grid": {"dimensions": {"width": width, "height": height}, "crsCode": crs,
                    "affineTransform": {"scaleX": transform.a, "shearX": 0, "translateX": x0,
                                        "shearY": 0, "scaleY": transform.e, "translateY": y1}}}
    for k in range(retries):
        try:
            arr = ee.data.computePixels(req)
            break
        except Exception as e:
            if k == retries - 1:
                raise
            time.sleep(10 * (k + 1))
    out = np.stack([arr[b].astype(np.float32) for b in S1_BANDS])
    out[~np.isfinite(out)] = np.nan
    return out


def s1_dir(images_dir: Path) -> Path:
    return images_dir.parent / f"{images_dir.name}_s1"


def one(img_path: Path, years) -> str:
    dst = s1_dir(img_path.parent) / img_path.name
    if dst.exists():
        return "skip"
    with rasterio.open(img_path) as s:
        prof = s.profile
    arr = fetch(str(prof["crs"]), prof["transform"], prof["width"], prof["height"], *years)
    prof.update(count=len(S1_BANDS), dtype="float32", nodata=np.nan, compress="deflate")
    tmp = dst.with_suffix(".tmp")
    with rasterio.open(tmp, "w", **prof) as d:
        d.write(arr)
        d.descriptions = tuple(S1_BANDS)
    tmp.rename(dst)
    return f"ok nan {np.isnan(arr).mean():.3f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--images", required=True)
    ap.add_argument("--meta", default=None, help="CSV con patch_id, year_before, year_after")
    ap.add_argument("--years", type=int, nargs=2, default=[2024, 2025])
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    init()
    d = Path(a.images)
    s1_dir(d).mkdir(exist_ok=True)
    paths = sorted(d.glob("*.tif"))
    years = {p.stem: tuple(a.years) for p in paths}
    if a.meta:
        m = pd.read_csv(a.meta)
        years.update({r.patch_id: (int(r.year_before), int(r.year_after)) for r in m.itertuples()})
    paths = paths[: a.limit] if a.limit else paths
    t0, n_err = time.time(), 0
    with ThreadPoolExecutor(a.threads) as ex:
        futs = {ex.submit(one, p, years[p.stem]): p for p in paths}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                msg = f.result()
            except Exception as e:
                n_err += 1
                msg = f"ERROR {type(e).__name__}: {str(e)[:150]}"
            if i % 100 == 0 or msg.startswith("ERROR") or i == len(futs):
                print(f"[{i}/{len(futs)}] {futs[f].stem} {msg} ({time.time() - t0:.0f} s)", flush=True)
    print(f"fin: {len(paths)} parches, {n_err} errores -> {s1_dir(d)}")


if __name__ == "__main__":
    main()
