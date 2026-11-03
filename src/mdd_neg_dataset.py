"""Parches de Madre de Dios con negativos explícitos: chacra, pasto, minería y aperturas grandes.

Bloques de 10,24 km en la frontera agrícola y minera según MapBiomas Perú colección 3 (2024), lejos
(> 15 km) de todas las zonas de prueba de outputs/predictions y fuera de los bbox de Tambopata y
Tahuamanu del dataset v2. Sentinel-2 con src/s2_local (mismo par que v2, 2024→2025).

Máscaras por parche: banda 1 = clase antrópica MapBiomas 2024 (15, 18, 21, 24, 25, 30), banda 2 = minería (30).

Etiqueta v8neg (`--labels`):
  0   = sin cambio, y cambios de la regla v3 sobre o junto a (60 m) clases antrópicas o en aperturas
        gruesas (> ~50 m de ancho): rozas, bordes de chacra, minería
  255 = otros cambios (pueden ser tala, no se sabe)
  nunca 1: estos parches solo enseñan qué NO es tala

    python -m src.mdd_neg_dataset build --name mddneg --n_blocks 24
    python -m src.mdd_neg_dataset labels --name mddneg
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import resource
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

BLOCK_PX, PATCH = 1024, 256
BLOCK_M = BLOCK_PX * 10
EPSG = 32719
MB = "projects/mapbiomas-public/assets/peru/collection3/mapbiomas_peru_collection3_integration_v1"
ANTHRO = [15, 18, 21, 24, 25, 30]
FOREST = [3, 6]
MDD_BBOX = (-72.4, -13.4, -68.65, -9.9)
V2_BBOX = [(-70.3094, -13.1824, -69.7411, -12.7173), (-69.871, -11.1611, -69.5892, -10.9289)]
ROOT = Path("data/mddneg")


def ee_init():
    import ee
    ee.Initialize(project="geeproject-510101", opt_url="https://earthengine-highvolume.googleapis.com")
    return ee


def test_centers() -> list[tuple[float, float]]:
    out = []
    for f in Path("outputs/predictions").glob("*/resumen.json"):
        out.append(tuple(json.loads(f.read_text())["centro"]))
    return out


def block_stats() -> pd.DataFrame:
    from pyproj import Transformer
    ee = ee_init()
    to_m = Transformer.from_crs("EPSG:4326", f"EPSG:{EPSG}", always_xy=True)
    to_ll = Transformer.from_crs(f"EPSG:{EPSG}", "EPSG:4326", always_xy=True)
    (xa, xb), (ya, yb) = to_m.transform([MDD_BBOX[0], MDD_BBOX[2]], [MDD_BBOX[1], MDD_BBOX[3]])
    cells = []
    for bx in range(int(xa // BLOCK_M), int(xb // BLOCK_M) + 1):
        for by in range(int(ya // BLOCK_M), int(yb // BLOCK_M) + 1):
            lon, lat = to_ll.transform((bx + .5) * BLOCK_M, (by + .5) * BLOCK_M)
            cells.append(dict(block_id=f"{EPSG}_{bx}_{by}", bx=bx, by=by, lon=lon, lat=lat))
    c = pd.DataFrame(cells)
    tests = test_centers()
    kx = lambda lat: 111.32 * math.cos(math.radians(lat))
    far = [all(math.hypot((r.lon - lo) * kx(r.lat), (r.lat - la) * 110.57) > 15 for lo, la in tests) for r in c.itertuples()]
    out_v2 = [all(not (b[0] - .05 <= r.lon <= b[2] + .05 and b[1] - .05 <= r.lat <= b[3] + .05) for b in V2_BBOX) for r in c.itertuples()]
    c = c[np.array(far) & np.array(out_v2)].reset_index(drop=True)

    mdd = ee.FeatureCollection("FAO/GAUL/2015/level1").filter(ee.Filter.eq("ADM1_NAME", "Madre de Dios"))
    lc = ee.Image(MB).select("classification_2024")
    img = ee.Image.cat([lc.remap(ANTHRO, [1] * len(ANTHRO), 0).rename("anthro"), lc.eq(30).rename("mine"),
                        lc.remap(FOREST, [1] * len(FOREST), 0).rename("forest")]).clipToCollection(mdd)
    feats = []
    for r in c.itertuples():
        g = ee.Geometry.Rectangle([r.bx * BLOCK_M, r.by * BLOCK_M, (r.bx + 1) * BLOCK_M, (r.by + 1) * BLOCK_M],
                                  f"EPSG:{EPSG}", False)
        feats.append(ee.Feature(g, {"block_id": r.block_id}))
    stats = img.reduceRegions(ee.FeatureCollection(feats), ee.Reducer.mean().combine(ee.Reducer.count(), sharedInputs=True), 100).getInfo()
    s = pd.DataFrame([f["properties"] for f in stats["features"]]).rename(columns={"anthro_mean": "anthro", "mine_mean": "mine", "forest_mean": "forest"})
    return c.merge(s, on="block_id")


def select_blocks(n_blocks: int, seed: int = 11) -> pd.DataFrame:
    c = block_stats()
    c = c[(c.anthro_count > 9000) & c.anthro.between(0.08, 0.6) & (c.forest >= 0.3)]
    rng = np.random.default_rng(seed)
    mine = c[c.mine >= 0.03]
    agri = c[c.mine < 0.03]
    k = min(len(mine), n_blocks // 3)
    pick = pd.concat([mine.sample(k, random_state=seed), agri.sample(min(len(agri), n_blocks - k), random_state=seed)])
    pick["kind"] = np.where(pick.mine >= 0.03, "mineria", "agro")
    print(f"candidatos {len(c)} (mineria {len(mine)}, agro {len(agri)}) -> elegidos {len(pick)}", flush=True)
    return pick.reset_index(drop=True)


def mapbiomas_block(x0, y1):
    ee = ee_init()
    lc = ee.Image(MB).select("classification_2024")
    img = ee.Image.cat([lc.remap(ANTHRO, [1] * len(ANTHRO), 0), lc.eq(30)]).rename(["anthro", "mine"]).toUint8()
    req = {"expression": img, "fileFormat": "NUMPY_NDARRAY",
           "grid": {"dimensions": {"width": BLOCK_PX, "height": BLOCK_PX}, "crsCode": f"EPSG:{EPSG}",
                    "affineTransform": {"scaleX": 10, "shearX": 0, "translateX": x0, "shearY": 0, "scaleY": -10, "translateY": y1}}}
    a = ee.data.computePixels(req)
    return np.stack([a["anthro"], a["mine"]]).astype(np.uint8)


def process_block(block: dict, pair, out: Path) -> list[dict]:
    import rasterio
    from affine import Affine
    from pyproj import Transformer

    from src.s2_local import features_from_composites, load_season

    bid = block["block_id"]
    done = out / "blocks_done" / f"{bid}.json"
    if done.exists():
        return json.loads(done.read_text())
    x0, y1 = block["bx"] * BLOCK_M, (block["by"] + 1) * BLOCK_M
    crs = f"EPSG:{EPSG}"
    masks = mapbiomas_block(x0, y1)
    c0, n0 = load_season(x0, y1, crs, pair[0], BLOCK_PX, BLOCK_PX)
    c1, n1 = load_season(x0, y1, crs, pair[1], BLOCK_PX, BLOCK_PX)
    feats, valid = features_from_composites(c0, c1)
    tr = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    (out / "images").mkdir(parents=True, exist_ok=True); (out / "masks").mkdir(parents=True, exist_ok=True)
    rows = []
    for r in range(BLOCK_PX // PATCH):
        for c in range(BLOCK_PX // PATCH):
            sl = (slice(r * PATCH, (r + 1) * PATCH), slice(c * PATCH, (c + 1) * PATCH))
            pid = f"{out.name}_{bid}_r{r}_c{c}"
            px0, py1 = x0 + c * PATCH * 10, y1 - r * PATCH * 10
            prof = dict(driver="GTiff", width=PATCH, height=PATCH, crs=crs, transform=Affine(10, 0, px0, 0, -10, py1),
                        compress="deflate", tiled=True, blockxsize=256, blockysize=256)
            with rasterio.open(out / "images" / f"{pid}.tif", "w", count=15, dtype="float32", nodata=np.nan, **prof) as dst:
                dst.write(feats[:, sl[0], sl[1]])
            with rasterio.open(out / "masks" / f"{pid}.tif", "w", count=2, dtype="uint8", **prof) as dst:
                dst.write(masks[:, sl[0], sl[1]])
            lo, la = tr.transform(px0 + PATCH * 5, py1 - PATCH * 5)
            rows.append({"patch_id": pid, "block_id": bid, "kind": block["kind"], "epsg": EPSG, "x0": px0, "y1": py1,
                         "lon_center": lo, "lat_center": la, "year_before": pair[0], "year_after": pair[1],
                         "anthro_frac": float(masks[0][sl].mean()), "mine_frac": float(masks[1][sl].mean()),
                         "valid_frac": float(valid[sl].mean()), "n_scenes_t0": n0, "n_scenes_t1": n1})
    done.parent.mkdir(parents=True, exist_ok=True)
    done.write_text(json.dumps(rows))
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2
    print(f"  {bid}: escenas {n0}+{n1}, RAM pico del worker {rss:.1f} GB", flush=True)
    return rows


def build(a) -> None:
    out = ROOT.parent / a.name
    out.mkdir(parents=True, exist_ok=True)
    bcsv = out / "blocks.csv"
    blocks = pd.read_csv(bcsv) if bcsv.exists() else select_blocks(a.n_blocks)
    blocks.to_csv(bcsv, index=False)
    print(blocks[["block_id", "kind", "lon", "lat", "anthro", "mine", "forest"]].round(3).to_string(), flush=True)
    rows, pending = [], blocks.to_dict("records")
    ctx = mp.get_context("spawn")
    for attempt in (1, 2):
        failed = []
        with ProcessPoolExecutor(a.workers, mp_context=ctx, max_tasks_per_child=3) as ex:
            futs = {ex.submit(process_block, b, a.pair, out): b for b in pending}
            for i, f in enumerate(as_completed(futs), 1):
                bid = futs[f]["block_id"]
                try:
                    rows += f.result()
                    print(f"[{i}/{len(futs)}] {bid} ok", flush=True)
                except Exception as e:
                    failed.append(futs[f])
                    print(f"[{i}/{len(futs)}] {bid} ERROR {type(e).__name__}: {str(e)[:200]}", flush=True)
        if not failed:
            break
        pending = failed
    pd.DataFrame(rows).to_csv(out / "metadata.csv", index=False)
    print(f"{len(rows)} parches -> {out}")


def neg_label(img, m):
    from scipy import ndimage as ndi

    from src.refine_labels import IDX, refine
    rule, info, uncertain = refine(img, np.zeros(m.shape[1:], np.uint8), return_uncertain=True)
    lab = np.zeros(m.shape[1:], np.uint8)
    if info["noisy"]:
        return lab, {**info, "neg_frac": 0.0, "ign_frac": 0.0}
    valid = np.isfinite(img[IDX["dNDFI"]])
    t1 = np.nan_to_num(img[IDX["NDFI_t1"]])
    thick = ndi.binary_dilation(ndi.binary_erosion(valid & (t1 < 0.5), iterations=2), iterations=5)
    near = ndi.binary_dilation(m[0] > 0, iterations=6)
    change = (rule > 0) | uncertain
    hard = change & (near | thick)
    lab[change & ~hard] = 255
    return lab, {**info, "neg_frac": float(hard.mean()), "ign_frac": float((lab == 255).mean())}


def labels(a) -> None:
    import rasterio
    d = ROOT.parent / a.name
    meta = pd.read_csv(d / "metadata.csv")
    (d / "labels_v8").mkdir(exist_ok=True)
    rows = []
    for pid in meta.patch_id:
        with rasterio.open(d / "images" / f"{pid}.tif") as s:
            img = s.read().astype(np.float32)
        with rasterio.open(d / "masks" / f"{pid}.tif") as s:
            m = s.read(); prof = s.profile
        lab, info = neg_label(img, m)
        prof.update(count=1, dtype="uint8")
        with rasterio.open(d / "labels_v8" / f"{pid}.tif", "w", **prof) as dst:
            dst.write(lab[None])
        rows.append({"patch_id": pid, **{k: info[k] for k in ("noisy", "neg_frac", "ign_frac")}})
    info = pd.DataFrame(rows)
    meta = meta.drop(columns=[c for c in info.columns if c != "patch_id" and c in meta.columns]).merge(info, on="patch_id")
    meta.to_csv(d / "metadata.csv", index=False)
    print(meta.groupby("kind").agg(n=("patch_id", "size"), noisy=("noisy", "sum"), neg=("neg_frac", "mean"),
                                   ign=("ign_frac", "mean"), anthro=("anthro_frac", "mean")).round(4).to_string())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("cmd", choices=["select", "build", "labels"])
    ap.add_argument("--name", default="mddneg")
    ap.add_argument("--n_blocks", type=int, default=24)
    ap.add_argument("--pair", type=int, nargs=2, default=[2024, 2025])
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    if a.cmd == "select":
        print(select_blocks(a.n_blocks).round(3).to_string())
    elif a.cmd == "build":
        build(a)
    else:
        labels(a)


if __name__ == "__main__":
    main()
