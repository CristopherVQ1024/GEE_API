"""
dataset.py
==========
Dataset de PyTorch para parches de Sentinel-2 (8 bandas) + máscara binaria
de tala selectiva/degradación (ver src/labels.py para cómo se genera esa
máscara).

Espera que, tras exportar desde GEE (src/gee_exporter.py) y descargar de
Drive, tengas dos carpetas paralelas con el mismo nombre de archivo por
parche:
    data/processed/images/tile_r000_c012.tif   (8 bandas, float32)
    data/processed/masks/tile_r000_c012.tif    (1 banda, uint8, 0/1)

Y opcionalmente un CSV de metadatos (uno por parche) con al menos:
    patch_id, lon_center, lat_center, fold
generado por src/spatial_split.py, para poder filtrar por fold en
train.py/evaluate.py sin tener que volver a tocar los rasters.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset

# Debe coincidir con feature_bands de bands.json (notebook 01_exploratory_analysis_v2):
# bitemporal 2024->2025 con NDFI. 15 bandas.
BAND_NAMES = [
    "B2", "B3", "B4", "B8", "B11", "B12",
    "NDVI_t1", "NDFI_t0", "NDFI_t1", "dNDFI",
    "NPV_t1", "Soil_t1", "sigma_NIR_t0", "sigma_NIR_t1", "dNBR",
]


S1_BANDS = ["VV_t1", "VH_t1", "dVV", "dVH", "VH_p10_anom"]


def _read_raster(path: str) -> np.ndarray:
    with rasterio.open(path) as src:
        return src.read().astype(np.float32)


def read_image(path: str, n_channels: Optional[int] = None) -> np.ndarray:
    """Parche óptico y, si el modelo pide más canales, las bandas Sentinel-1 de `<carpeta>_s1/`."""
    img = _read_raster(path)
    if n_channels and n_channels > img.shape[0]:
        p = Path(path)
        s1 = _read_raster(str(p.parent.parent / f"{p.parent.name}_s1" / p.name))
        img = np.concatenate([img, s1[: n_channels - img.shape[0]]])
    return img


class SelectiveLoggingDataset(Dataset):
    """
    image_paths, mask_paths: listas alineadas (misma longitud, mismo orden)
        con las rutas a cada parche de imagen/máscara.
    transform: callable estilo albumentations que recibe/retorna
        {'image': HxWxC, 'mask': HxWx1} — ver notebooks para un ejemplo de
        pipeline de aumentación (flip/rotación; EVITA aumentos que alteren
        el valor espectral como brightness/contrast agresivo, ya que aquí
        el valor físico de reflectancia importa).
    normalize_stats: dict opcional {"mean": [C], "std": [C]} calculado
        sobre el set de entrenamiento (ver utils/compute_norm_stats en el
        notebook exploratorio) para normalizar cada banda.
    """

    def __init__(
        self,
        image_paths: list[str],
        mask_paths: list[str],
        transform: Optional[Callable] = None,
        normalize_stats: Optional[dict] = None,
        n_channels: Optional[int] = None,
    ):
        assert len(image_paths) == len(mask_paths), "image_paths y mask_paths deben tener la misma longitud"
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.transform = transform
        self.normalize_stats = normalize_stats
        self.n_channels = n_channels

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int):
        img = read_image(self.image_paths[idx], self.n_channels)  # (C, H, W)
        mask = _read_raster(self.mask_paths[idx])           # (1, H, W) o (H, W)

        if mask.ndim == 2:
            mask = np.expand_dims(mask, axis=0)
        # Recorte cuadrado: los parches GEE miden 256x257 y los de DETER 256x256 (lotes mixtos)
        s = min(img.shape[1], img.shape[2])
        img, mask = img[:, :s, :s], mask[:1, :s, :s]

        if self.normalize_stats is not None:
            mean = np.array(self.normalize_stats["mean"], dtype=np.float32).reshape(-1, 1, 1)
            std = np.array(self.normalize_stats["std"], dtype=np.float32).reshape(-1, 1, 1)
            img = (img - mean) / np.clip(std, 1e-6, None)

        # Reemplaza NaN (píxeles inválidos por nubes/mosaico) por 0 DESPUÉS de
        # normalizar (0 = media de la banda), para no romper el entrenamiento.
        img = np.nan_to_num(img, nan=0.0)
        mask = np.nan_to_num(mask, nan=0.0)

        if self.transform is not None:
            # albumentations espera HWC
            img_hwc = np.transpose(img, (1, 2, 0))
            mask_hwc = np.transpose(mask, (1, 2, 0))
            augmented = self.transform(image=img_hwc, mask=mask_hwc)
            img = np.transpose(augmented["image"], (2, 0, 1))
            mask = np.transpose(augmented["mask"], (2, 0, 1))

        return torch.from_numpy(img.copy()).float(), torch.from_numpy(mask.copy()).float()


def build_paths_from_ids(patch_ids: list[str], images_dir: str, masks_dir: str,
                          ext: str = ".tif") -> tuple[list[str], list[str]]:
    """Convierte una lista de patch_id en rutas de imagen/máscara, asumiendo el layout estándar."""
    images_dir, masks_dir = Path(images_dir), Path(masks_dir)
    image_paths = [str(images_dir / f"{pid}{ext}") for pid in patch_ids]
    mask_paths = [str(masks_dir / f"{pid}{ext}") for pid in patch_ids]
    return image_paths, mask_paths


def compute_normalization_stats(image_paths: list[str], n_channels: Optional[int] = None) -> dict:
    """
    Calcula media/desviación estándar por banda sobre un conjunto de
    parches (usa SOLO parches de entrenamiento, nunca de validación/test,
    para no filtrar información). Devuelve {"mean": [...], "std": [...]}.
    """
    sums, sq_sums, count = None, None, 0
    for p in image_paths:
        img = read_image(p, n_channels)  # (C, H, W)
        c = img.shape[0]
        if sums is None:
            sums = np.zeros(c, dtype=np.float64)
            sq_sums = np.zeros(c, dtype=np.float64)
        flat = img.reshape(c, -1)
        sums += np.nansum(flat, axis=1)
        sq_sums += np.nansum(flat ** 2, axis=1)
        count += flat.shape[1]

    mean = sums / count
    var = sq_sums / count - mean ** 2
    std = np.sqrt(np.clip(var, 1e-12, None))
    return {"mean": mean.tolist(), "std": std.tolist()}
