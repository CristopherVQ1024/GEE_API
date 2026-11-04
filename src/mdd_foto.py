"""Conjunto fotointerpretado de Madre de Dios: parches nuevos etiquetados a mano, para entrenar y como test.

Bloques de 10,24 km (16 parches de 2,56 km) en tres paisajes: bosque dentro de concesiones maderables,
frontera agrícola y minería. Lejos de las zonas de prueba, de v2 y de mddneg. Los bloques se reparten
entre `train` y `test` por bloque entero; los de test nunca se usan para entrenar.

    python -m src.mdd_foto select
    python -m src.mdd_foto build --workers 2
    python -m src.mdd_foto chips
    python -m src.mdd_foto masks --labels data/mddfoto/labels_claude.csv
    python -m src.mdd_foto eval --ckpt outputs/v7c/checkpoints outputs/v9/checkpoints

Etiqueta de parche (label_foto.py): si, no, otro, dudoso.
Máscara de entrenamiento (`masks`):
  si          cambios de la regla v3 lejos de lo antrópico = 1, cambios antrópicos o gruesos = 0,
              resto con dNDFI < -0,15 = 255
  no u otro   todo 0: la regla se equivocó en todo el parche
  dudoso      fuera del entrenamiento
"""
from __future__ import annotations

import argparse
import io
import json
import math
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src.mdd_neg_dataset import BLOCK_M, EPSG, block_stats, build as build_blocks

ROOT = Path("data/mddfoto")
CONC = Path("data/ref/serfor_concesiones_raw.geojson")
N_BLOCKS = {"concesion": 6, "frontera": 3, "mineria": 3}
N_TEST = {"concesion": 2, "frontera": 1, "mineria": 1}
WAYBACK = "https://wayback.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/WMTS/1.0.0/default028mm/MapServer/tile/{r}/{z}/{y}/{x}"
WAYBACK_CFG = "https://s3-us-west-2.amazonaws.com/config.maptiles.arcgis.com/waybackconfig.json"
ESRI_FECHAS = ("2024-06-06", None)


def select(a) -> None:
    if a.from_name:
        b = pd.read_csv(Path("data") / a.from_name / "blocks.csv")
        b = b[b.kind.isin(a.kinds)] if a.kinds else b
        ROOT.mkdir(parents=True, exist_ok=True)
        b.to_csv(ROOT / "blocks.csv", index=False)
        print(b[["block_id", "kind", "split"]].to_string())
        return
    import geopandas as gpd
    from shapely.geometry import box

    from src.concesiones import load
    c = block_stats()
    used = set(pd.read_csv("data/mddneg/blocks.csv").block_id)
    c = c[~c.block_id.isin(used) & (c.anthro_count > 9000)].copy()
    conc = load(CONC)
    mad = conc[conc.tipo == "maderable"].to_crs(EPSG).union_all()
    c["maderable"] = [box(r.bx * BLOCK_M, r.by * BLOCK_M, (r.bx + 1) * BLOCK_M, (r.by + 1) * BLOCK_M).intersection(mad).area / BLOCK_M ** 2
                      for r in c.itertuples()]
    c["alerta"] = radd_frac(c, a.pair)
    strata = {
        "concesion": c[(c.maderable >= 0.5) & (c.forest >= 0.8) & (c.mine < 0.01) & (c.alerta >= 0.0005)],
        "frontera": c[c.anthro.between(0.08, 0.5) & (c.forest >= 0.4) & (c.mine < 0.01) & (c.maderable < 0.2)],
        "mineria": c[(c.mine >= 0.03) & (c.forest >= 0.3)],
    }
    rng = np.random.default_rng(a.seed)
    pick = []
    for kind, cand in strata.items():
        print(f"{kind}: {len(cand)} candidatos", flush=True)
        for i in rng.permutation(len(cand)):
            r = cand.iloc[i]
            if all(max(abs(r.bx - p.bx), abs(r.by - p.by)) >= 2 for p in pick):
                pick.append(r.copy().rename(None))
                pick[-1]["kind"] = kind
            if sum(p["kind"] == kind for p in pick) == N_BLOCKS[kind]:
                break
    b = pd.DataFrame(pick).reset_index(drop=True)
    b["split"] = "train"
    for kind, k in N_TEST.items():
        idx = b[b.kind == kind].sample(k, random_state=a.seed).index
        b.loc[idx, "split"] = "test"
    ROOT.mkdir(parents=True, exist_ok=True)
    b.to_csv(ROOT / "blocks.csv", index=False)
    print(b[["block_id", "kind", "split", "lon", "lat", "anthro", "mine", "forest", "maderable", "alerta"]].round(4).to_string())


def radd_frac(c: pd.DataFrame, pair) -> list[float]:
    import ee
    radd = ee.Image(ee.ImageCollection("projects/radar-wur/raddalert/v1").filter(ee.Filter.stringContains("layer", "alert"))
                    .filterMetadata("geography", "equals", "sa").sort("system:time_end", False).first())
    d0, d1 = (pair[0] % 100) * 1000 + 274, (pair[1] % 100) * 1000 + 243
    ev = radd.select("Alert").gte(2).And(radd.select("Date").gte(d0)).And(radd.select("Date").lte(d1)).unmask(0).rename("radd")
    feats = [ee.Feature(ee.Geometry.Rectangle([r.bx * BLOCK_M, r.by * BLOCK_M, (r.bx + 1) * BLOCK_M, (r.by + 1) * BLOCK_M],
                                              f"EPSG:{EPSG}", False), {"block_id": r.block_id}) for r in c.itertuples()]
    st = ev.reduceRegions(ee.FeatureCollection(feats), ee.Reducer.mean(), 30).getInfo()["features"]
    d = {f["properties"]["block_id"]: f["properties"].get("mean", 0) or 0 for f in st}
    return [d.get(b, 0) for b in c.block_id]


def build(a) -> None:
    a.name = ROOT.name
    build_blocks(a)
    m = pd.read_csv(ROOT / "metadata.csv").drop(columns=["split"], errors="ignore")
    m = m.merge(pd.read_csv(ROOT / "blocks.csv")[["block_id", "split"]], on="block_id")
    m.to_csv(ROOT / "metadata.csv", index=False)
    print(m.groupby(["split", "kind"]).size())


def wayback_release(fecha: str | None) -> tuple[str, str]:
    cfg = json.load(urllib.request.urlopen(WAYBACK_CFG, timeout=60))
    rel = sorted(((v["itemTitle"].split()[-1].strip(")"), k) for k, v in cfg.items()))
    if fecha is None:
        return rel[-1]
    return max((r for r in rel if r[0] <= fecha), default=rel[0])


def tile(url: str):
    from PIL import Image
    for k in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            return Image.open(io.BytesIO(urllib.request.urlopen(req, timeout=60).read())).convert("RGB")
        except Exception:
            if k == 2:
                raise


def esri_bbox(lon0, lat0, lon1, lat1, release: str, z: int = 16, px: int = 512) -> np.ndarray:
    from PIL import Image
    n = 2 ** z
    fx = lambda lo: (lo + 180) / 360 * n
    fy = lambda la: (1 - math.asinh(math.tan(math.radians(la))) / math.pi) / 2 * n
    x0, x1, y0, y1 = fx(lon0), fx(lon1), fy(lat1), fy(lat0)
    tx, ty = range(int(x0), int(x1) + 1), range(int(y0), int(y1) + 1)
    canvas = Image.new("RGB", (256 * len(tx), 256 * len(ty)))
    for i, x in enumerate(tx):
        for j, y in enumerate(ty):
            canvas.paste(tile(WAYBACK.format(r=release, z=z, x=x, y=y)), (i * 256, j * 256))
    crop = canvas.crop((int((x0 - tx[0]) * 256), int((y0 - ty[0]) * 256), int((x1 - tx[0]) * 256), int((y1 - ty[0]) * 256)))
    return np.array(crop.resize((px, px), Image.LANCZOS))


def chip(row, rels, out: Path) -> str:
    import ee
    import matplotlib.pyplot as plt
    import rasterio
    from pyproj import Transformer

    from src.verify_chips import s2, thumb
    p = out / f"{row.patch_id}.png"
    if p.exists():
        return "skip"
    side = 256 * 10
    x0, y1 = row.x0, row.y1
    roi = ee.Geometry.Rectangle([x0, y1 - side, x0 + side, y1], f"EPSG:{EPSG}", False)
    tr = Transformer.from_crs(f"EPSG:{EPSG}", "EPSG:4326", always_xy=True)
    (lon0, lon1), (lat0, lat1) = tr.transform([x0, x0 + side], [y1 - side, y1])
    a, b = int(row.year_before), int(row.year_after)
    with rasterio.open(ROOT / "images" / f"{row.patch_id}.tif") as s:
        dn = s.read(10)
    panels = [
        (f"S2 {a} color", thumb(s2(a, roi), roi, ["B4", "B3", "B2"], 0, 0.12)),
        (f"S2 {b} color", thumb(s2(b, roi), roi, ["B4", "B3", "B2"], 0, 0.12)),
        (f"S2 {a} SWIR", thumb(s2(a, roi), roi, ["B12", "B8", "B4"], 0, 0.4)),
        (f"S2 {b} SWIR", thumb(s2(b, roi), roi, ["B12", "B8", "B4"], 0, 0.4)),
        ("dNDFI, rojo = pérdida", dn),
        (f"Esri publicado {rels[0][0]}", esri_bbox(lon0, lat0, lon1, lat1, rels[0][1])),
        (f"Esri publicado {rels[1][0]}", esri_bbox(lon0, lat0, lon1, lat1, rels[1][1])),
    ]
    fig, ax = plt.subplots(2, 4, figsize=(20, 10))
    for k, (t, im) in enumerate(panels):
        if im.ndim == 2:
            ax.flat[k].imshow(im, cmap="RdBu", vmin=-0.3, vmax=0.3)
        else:
            ax.flat[k].imshow(im)
        ax.flat[k].set_title(t)
    ax.flat[7].imshow(panels[6][1][128:384, 128:384])
    ax.flat[7].set_title("Esri reciente, centro ampliado x2")
    for x in ax.flat:
        x.set_xticks([]); x.set_yticks([])
    fig.suptitle(f"{row.patch_id}   2,56 km de lado")
    fig.tight_layout()
    fig.savefig(p, dpi=60)
    plt.close(fig)
    return "ok"


def chips(a) -> None:
    import ee

    import src.verify_chips as vc
    ee.Initialize(project="geeproject-510101")
    vc.PX = 512
    m = pd.read_csv(ROOT / "metadata.csv")
    if a.limit:
        m = m.head(a.limit)
    rels = [wayback_release(f) for f in ESRI_FECHAS]
    print("Esri Wayback:", rels, flush=True)
    out = ROOT / "chips"
    out.mkdir(exist_ok=True)
    with ThreadPoolExecutor(a.threads) as ex:
        for i, (pid, r) in enumerate(zip(m.patch_id, ex.map(lambda row: _safe(chip, row, rels, out), m.itertuples())), 1):
            if i % 20 == 0 or r.startswith("ERROR"):
                print(f"[{i}/{len(m)}] {pid} {r}", flush=True)
    print(f"fin -> {out}")


def _safe(f, *args) -> str:
    try:
        return f(*args)
    except Exception as e:
        return f"ERROR {type(e).__name__}: {str(e)[:150]}"


def final_labels(user: Path = ROOT / "labels_usuario.csv", claude: Path = ROOT / "labels_claude.csv") -> pd.DataFrame:
    parts = []
    if user.exists():
        parts.append(pd.read_csv(user)[["patch_id", "label"]].assign(origen="usuario"))
    if claude.exists():
        c = pd.read_csv(claude)[["patch_id", "label"]].assign(origen="claude")
        parts.append(c[~c.patch_id.isin(parts[0].patch_id)] if parts else c)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["patch_id", "label", "origen"])


def masks(a) -> None:
    import rasterio

    from src.mdd_neg_dataset import neg_label
    m = pd.read_csv(ROOT / "metadata.csv")
    lab = final_labels(Path(a.user), Path(a.labels)).set_index("patch_id")
    m = m[(m.split == "train") & m.patch_id.isin(lab.index)].copy()
    m["label"] = m.patch_id.map(lab.label)
    m["origen"] = m.patch_id.map(lab.origen)
    m = m[m.label.isin(["si"] if a.solo_si else ["si", "no", "otro"])]
    (ROOT / "labels_foto").mkdir(exist_ok=True)
    rows = []
    for r in m.itertuples():
        with rasterio.open(ROOT / "images" / f"{r.patch_id}.tif") as s:
            img = s.read().astype(np.float32)
        with rasterio.open(ROOT / "masks" / f"{r.patch_id}.tif") as s:
            mb = s.read(); prof = s.profile
        neg, info = neg_label(img, mb)
        if r.label == "si":
            y = np.where(neg == 255, 1, neg).astype(np.uint8)
            y[(y == 0) & (np.nan_to_num(img[9]) < -0.15)] = 255
        else:
            y = np.zeros_like(neg)
        prof.update(count=1, dtype="uint8")
        with rasterio.open(ROOT / "labels_foto" / f"{r.patch_id}.tif", "w", **prof) as dst:
            dst.write(y[None])
        rows.append({"patch_id": r.patch_id, "pos_frac": float((y == 1).mean()), "noisy": info["noisy"]})
    m = m.merge(pd.DataFrame(rows), on="patch_id")
    m.to_csv(ROOT / "train_labeled.csv", index=False)
    print(m.groupby(["label", "origen"]).agg(n=("patch_id", "size"), pos=("pos_frac", "mean"), noisy=("noisy", "sum")).round(4))
    from src.build_v8_metadata import COLS, fold_of
    t = m[~m.noisy.astype(bool) & (m.valid_frac >= 0.8)].copy()
    t["image_path"] = str(ROOT / "images") + "/" + t.patch_id + ".tif"
    t["mask_path"] = str(ROOT / "labels_foto") + "/" + t.patch_id + ".tif"
    t["fold"] = t.block_id.map(fold_of)
    t["source"] = "mddfoto"
    out = pd.concat([pd.read_csv(a.base)[COLS], t[COLS]], ignore_index=True)
    out.to_csv(a.out, index=False)
    print(f"{len(t)} parches fotointerpretados + base {a.base} -> {a.out}")


def eval_(a) -> None:
    import torch
    from sklearn.metrics import average_precision_score, roc_auc_score

    from src.evaluate import get_device, load_config, load_fold_checkpoints
    from src.evaluate_patch_level import auc_ci, predict, scores
    cfg, dev = load_config(), get_device()
    m = pd.read_csv(ROOT / "metadata.csv")
    lab = final_labels(Path(a.user), Path("/nonexistent")) if a.solo_usuario else final_labels(Path(a.user), Path(a.labels))
    d = m[m.split == a.split].merge(lab, on="patch_id")
    d = d[d.label != "dudoso"]
    y = (d.label == "si").astype(int).values
    print(f"{a.split}: {len(d)} parches, {y.sum()} sí, origen {d.origen.value_counts().to_dict()}")
    res = {}
    for ck in a.ckpt:
        models = load_fold_checkpoints(ck, cfg["model"], dev)
        s = []
        for pid in d.patch_id:
            p = np.mean([predict(md, str(ROOT / "images" / f"{pid}.tif"), dev) for md in models], axis=0)
            s.append(scores(p)["top100"])
        torch.cuda.empty_cache()
        s = np.array(s)
        tag = Path(ck).parent.name
        res[tag] = {"n": len(d), "pos": int(y.sum()), "auc": round(roc_auc_score(y, s), 3), "auc_ic95": auc_ci(y, s),
                    "ap": round(average_precision_score(y, s), 3), "base": round(y.mean(), 3)}
        d[f"top100_{tag}"] = s
        print(tag, res[tag], flush=True)
    Path("outputs/foto_eval").mkdir(parents=True, exist_ok=True)
    d.to_csv(f"outputs/foto_eval/scores_{ROOT.name}_{a.split}.csv", index=False)
    json.dump(res, open(f"outputs/foto_eval/metrics_{ROOT.name}_{a.split}.json", "w"), indent=1)


def main() -> None:
    global ROOT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("cmd", choices=["select", "build", "chips", "masks", "eval"])
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--pair", type=int, nargs=2, default=[2024, 2025])
    ap.add_argument("--n_blocks", type=int, default=0)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--labels", default=str(ROOT / "labels_claude.csv"))
    ap.add_argument("--user", default=str(ROOT / "labels_usuario.csv"))
    ap.add_argument("--ckpt", nargs="+", default=["outputs/v7c/checkpoints"])
    ap.add_argument("--split", default="test")
    ap.add_argument("--solo_usuario", action="store_true")
    ap.add_argument("--solo_si", action="store_true")
    ap.add_argument("--base", default="data/processed/patches_metadata_v4.csv")
    ap.add_argument("--out", default="data/processed/patches_metadata_v9.csv")
    ap.add_argument("--name", default="mddfoto")
    ap.add_argument("--from_name", default=None, help="copiar los bloques de otro conjunto")
    ap.add_argument("--kinds", nargs="*", default=None)
    a = ap.parse_args()
    ROOT = Path("data") / a.name
    if a.labels == str(Path("data/mddfoto/labels_claude.csv")):
        a.labels, a.user = str(ROOT / "labels_claude.csv"), str(ROOT / "labels_usuario.csv")
    {"select": select, "build": build, "chips": chips, "masks": masks, "eval": eval_}[a.cmd](a)


if __name__ == "__main__":
    main()
