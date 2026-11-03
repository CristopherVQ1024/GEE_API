"""Máscara de títulos habilitantes de SERFOR para filtrar y evaluar detecciones.

Capa: geo.serfor.gob.pe Visor/Modalidad_Acceso capa 0 (concesiones forestales), descargada en
data/ref/serfor_concesiones_raw.geojson. Clasifica cada detección por el tipo de concesión donde cae
y resume la precisión verificada a ojo y la densidad de detecciones por tipo.

    python -m src.concesiones --csv data/verification/to_review.csv data/verification/hindcast_peru_review.csv
    python -m src.concesiones --filtrar outputs/predictions/<zona> --tipos maderable
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import box, shape

from src.hindcast_deter import wilson

RAW = Path("data/ref/serfor_concesiones_raw.geojson")
TIPOS = {80204: "maderable", 80203: "castana", 80206: "reforestacion", 80201: "conservacion", 80202: "ecoturismo"}


def load(raw: Path = RAW) -> gpd.GeoDataFrame:
    g = gpd.read_file(raw)
    g = g[g.ESTCON == 1].copy()
    g["tipo"] = g.TIPCON.map(TIPOS).fillna("otro")
    g["geometry"] = g.geometry.make_valid()
    return g[["tipo", "CONTRA", "geometry"]]


def tag(lon, lat, conc: gpd.GeoDataFrame) -> list[str]:
    pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(lon, lat), crs=4326)
    j = gpd.sjoin(pts, conc, how="left", predicate="within")
    # maderable gana si hay superposición
    prio = {t: i for i, t in enumerate(["maderable", "castana", "reforestacion", "conservacion", "ecoturismo", "otro"])}
    j["p"] = j.tipo.map(prio).fillna(99)
    return j.sort_values("p").groupby(level=0).tipo.first().fillna("fuera").reindex(range(len(pts))).tolist()


def report(csvs: list[str], conc) -> None:
    d = pd.concat([pd.read_csv(c).assign(fuente=Path(c).stem) for c in csvs], ignore_index=True)
    d["tipo"] = tag(d.lon, d.lat, conc)
    d["tala"] = d.veredicto.eq("tala")
    d["estricto"] = d.tala & d.notas.fillna("").str.startswith("ESTRICTO")
    print("Precisión verificada por tipo de título (tala / revisadas)")
    for (f, t), s in d.groupby(["fuente", "tipo"]):
        lo, hi = wilson(int(s.tala.sum()), len(s))
        print(f"  {f:<22} {t:<14} {s.tala.sum():>3}/{len(s):<3} = {s.tala.mean():.2f} (IC95 {lo:.2f}-{hi:.2f})  "
              f"estricto {s.estricto.sum()}  otros {s[~s.tala].veredicto.value_counts().to_dict()}")
    for t in ["maderable", "fuera"]:
        s = d[d.tipo.eq(t) if t == "fuera" else d.tipo.eq(t)]
        lo, hi = wilson(int(s.tala.sum()), len(s))
        print(f"  TOTAL {t:<14} {s.tala.sum()}/{len(s)} = {s.tala.mean() if len(s) else 0:.2f} (IC95 {lo:.2f}-{hi:.2f})")


def zone_cover(conc, zonas: list[str]) -> None:
    print("\nCobertura de títulos por zona de predicción")
    for z in zonas:
        r = json.loads((Path(z) / "resumen.json").read_text())
        b = r.get("bbox") or r.get("bbox_wgs84")
        if not b:
            continue
        zb = gpd.GeoSeries([box(*b)], crs=4326).to_crs(32719)
        c = conc.to_crs(32719)
        inter = c[c.intersects(zb.iloc[0])].copy()
        inter["a"] = inter.intersection(zb.iloc[0]).area
        frac = inter.groupby("tipo").a.sum() / zb.area.iloc[0]
        print(f"  {Path(z).name:<32} " + "  ".join(f"{k} {v:.2f}" for k, v in frac.items()))


def filtrar(zona: Path, conc, tipos: list[str]) -> None:
    gj = json.loads((zona / "detecciones.geojson").read_text())
    keep = conc[conc.tipo.isin(tipos)].union_all()
    feats = [f for f in gj["features"] if keep.contains(shape(f["geometry"]).centroid)]
    out = zona / f"detecciones_{'_'.join(tipos)}.geojson"
    out.write_text(json.dumps({**gj, "features": feats}))
    print(f"{zona.name}: {len(feats)}/{len(gj['features'])} detecciones dentro de {tipos} -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--csv", nargs="*", default=[])
    ap.add_argument("--zonas", nargs="*", default=[])
    ap.add_argument("--filtrar", nargs="*", default=[])
    ap.add_argument("--tipos", nargs="+", default=["maderable"])
    a = ap.parse_args()
    conc = load()
    print(f"{len(conc)} títulos vigentes: {conc.tipo.value_counts().to_dict()}")
    if a.csv:
        report(a.csv, conc)
    if a.zonas:
        zone_cover(conc, a.zonas)
    for z in a.filtrar:
        filtrar(Path(z), conc, a.tipos)


if __name__ == "__main__":
    main()
