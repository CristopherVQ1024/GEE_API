"""CSV para v8: el de v4 (MDD + DETER 2024 y 2025) más DETER train2023 y los negativos de MDD (mddneg).

Mismos folds que v4 para todo lo que ya estaba; los bloques nuevos reciben fold por hash del block_id,
la misma regla que build_v4_metadata. El modelo de 20 canales lee el radar de `<images>_s1/`.

    python -m src.build_v8_metadata
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import pandas as pd

COLS = ["patch_id", "lon_center", "lat_center", "fold", "image_path", "mask_path", "source"]


def fold_of(block_id: str, n: int = 5) -> str:
    return str(int(hashlib.md5(block_id.encode()).hexdigest(), 16) % n)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="data/processed/patches_metadata_v4.csv")
    ap.add_argument("--deter", nargs="*", default=["data/deter/train2023"])
    ap.add_argument("--neg", nargs="*", default=["data/mddneg"])
    ap.add_argument("--out", default="data/processed/patches_metadata_v8.csv")
    a = ap.parse_args()
    parts = [pd.read_csv(a.base)[COLS]]
    for d in a.deter:
        t = pd.read_csv(f"{d}/metadata.csv")
        t = t[(~t.noisy.astype(bool)) & (t.valid_frac >= 0.8)].copy()
        t["image_path"] = f"{d}/images/" + t.patch_id + ".tif"
        t["mask_path"] = f"{d}/labels_v4/" + t.patch_id + ".tif"
        t["fold"] = t.block_id.map(fold_of)
        t["source"] = "deter_" + t.uf
        parts.append(t[COLS])
    for d in a.neg:
        t = pd.read_csv(f"{d}/metadata.csv")
        t = t[(~t.noisy.astype(bool)) & (t.valid_frac >= 0.8)].copy()
        t["image_path"] = f"{d}/images/" + t.patch_id + ".tif"
        t["mask_path"] = f"{d}/labels_v8/" + t.patch_id + ".tif"
        t["fold"] = t.block_id.map(fold_of)
        t["source"] = "mddneg"
        parts.append(t[COLS])
    out = pd.concat(parts, ignore_index=True)
    has_s1 = out.image_path.map(lambda p: (Path(p).parent.parent / f"{Path(p).parent.name}_s1" / Path(p).name).exists())
    print(f"parches sin radar, se excluyen: {(~has_s1).sum()} {out[~has_s1].source.value_counts().to_dict()}")
    out = out[has_s1].reset_index(drop=True)
    out.to_csv(a.out, index=False)
    src = out.source.where(~out.source.str.startswith("deter"), "deter")
    print(out.groupby(["fold", src]).size().unstack(fill_value=0))
    print(f"{len(out)} parches -> {a.out}")


if __name__ == "__main__":
    main()
