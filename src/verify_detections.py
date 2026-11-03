"""Verificación independiente de las detecciones de predict_area (Google Earth).

Paso 1 (muestrear): junta las detecciones de outputs/predictions/*/resumen.json, toma una muestra
estratificada por confianza (semilla fija) y escribe un CSV para revisar a mano con enlaces a
Google Earth. Rellenar la columna `veredicto` con: tala | chacra | rebrote | otro | no_visible
(tala = claro/trocha cerrada en el año 1 y abierta en el año 2 en el historial de imágenes).

Paso 2 (resumir): lee el CSV revisado y calcula la precisión por confianza con IC de Wilson 95 %.

    python -m src.verify_detections sample --n_alta 25 --n_media 25 --n_baja 10
    python -m src.verify_detections summarize --csv data/verification/to_review.csv
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd

PRED_DIR = Path("outputs/predictions")
VERDICTS = {"tala", "chacra", "rebrote", "otro", "no_visible"}


def load_detections(pred_dir: Path = PRED_DIR, exclude: tuple[str, ...] = (), zonas: str = "*") -> pd.DataFrame:
    rows = []
    for f in sorted(pred_dir.glob(f"{zonas}/resumen.json")):
        zone = f.parent.name
        if zone in exclude:
            continue
        for d in json.loads(f.read_text()).get("detecciones", []):
            rows.append({"zona": zone, **d})
    return pd.DataFrame(rows)


def earth_link(lon: float, lat: float) -> str:
    # Vista con historial de imágenes: activar el reloj de «Imágenes históricas».
    return f"https://earth.google.com/web/@{lat:.6f},{lon:.6f},300a,600d,35y,0h,0t,0r"


def sample(args) -> None:
    df = load_detections(exclude=tuple(args.exclude), zonas=args.zonas)
    if df.empty:
        raise SystemExit("No hay detecciones en outputs/predictions/*/resumen.json")
    # Una zona duplicada (p. ej. sin_tta) contaría dos veces las mismas detecciones.
    want = {"alta": args.n_alta, "media": args.n_media, "baja": args.n_baja}
    parts = []
    for conf, n in want.items():
        sub = df[df["confianza"] == conf]
        parts.append(sub.sample(n=min(n, len(sub)), random_state=args.seed))
        print(f"{conf}: {len(sub)} disponibles, {len(parts[-1])} en la muestra")
    out = pd.concat(parts).sample(frac=1, random_state=args.seed).reset_index(drop=True)
    # Orden aleatorio y sin mostrar la confianza al revisar evita sesgar el veredicto.
    out["enlace_google_earth"] = [earth_link(r.lon, r.lat) for r in out.itertuples()]
    out["veredicto"] = ""
    out["notas"] = ""
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    print(f"Escrito {path} ({len(out)} detecciones). Revisar y rellenar `veredicto`.")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z**2 / n
    centro = (p + z**2 / (2 * n)) / den
    mitad = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return centro - mitad, centro + mitad


def summarize(args) -> None:
    df = pd.read_csv(args.csv)
    df["veredicto"] = df["veredicto"].fillna("").str.strip().str.lower()
    bad = set(df["veredicto"]) - VERDICTS - {""}
    if bad:
        raise SystemExit(f"Veredictos no válidos: {bad}. Usar {sorted(VERDICTS)}")
    rev = df[df["veredicto"] != ""]
    print(f"Revisadas {len(rev)} de {len(df)}")
    # no_visible (nubes/sin historial) no cuenta ni a favor ni en contra.
    ev = rev[rev["veredicto"] != "no_visible"]
    rows = []
    for conf in ["alta", "media", "baja", "alta+media", "todas"]:
        sub = ev if conf == "todas" else ev[ev["confianza"].isin(conf.split("+"))]
        k, n = int((sub["veredicto"] == "tala").sum()), len(sub)
        lo, hi = wilson(k, n)
        rows.append({"confianza": conf, "n": n, "tala": k,
                     "precision": round(k / n, 3) if n else None,
                     "ic95_bajo": round(lo, 3), "ic95_alto": round(hi, 3)})
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nOrigen de los falsos positivos:")
    print(ev[ev["veredicto"] != "tala"]["veredicto"].value_counts().to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--n_alta", type=int, default=25)
    s.add_argument("--n_media", type=int, default=25)
    s.add_argument("--n_baja", type=int, default=10)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--exclude", nargs="*", default=["zona_m69p89_m12p82_sin_tta"],
                   help="zonas a omitir (duplicados, controles)")
    s.add_argument("--zonas", default="*", help="patrón de carpetas, ej. hindcast_peru_2022_2023_*")
    s.add_argument("--out", default="data/verification/to_review.csv")
    s.set_defaults(fn=sample)
    r = sub.add_parser("summarize")
    r.add_argument("--csv", default="data/verification/to_review.csv")
    r.set_defaults(fn=summarize)
    a = ap.parse_args()
    a.fn(a)
