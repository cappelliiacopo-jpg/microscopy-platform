from __future__ import annotations
import io
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
import tifffile
from PIL import Image
from scipy import ndimage as ndi
from skimage import filters, measure, segmentation, feature, color


def load_image(data: bytes, filename: str) -> np.ndarray:
    name = filename.lower()
    if name.endswith((".tif", ".tiff")):
        arr = tifffile.imread(io.BytesIO(data))
    else:
        arr = np.array(Image.open(io.BytesIO(data)))
    arr = np.squeeze(arr)
    if arr.ndim < 2:
        raise ValueError("The image must have at least 2 dimensions")
    if arr.ndim == 3 and arr.shape[-1] in (3, 4) and arr.shape[0] > 4:
        arr = color.rgb2gray(arr[..., :3])
    elif arr.ndim == 3 and arr.shape[0] <= 4:
        arr = arr[0]
    while arr.ndim > 2:
        arr = arr.max(axis=0)
    arr = arr.astype(np.float32)
    lo, hi = np.percentile(arr, (0.5, 99.5))
    if hi <= lo:
        hi, lo = arr.max(), arr.min()
    return np.clip((arr - lo) / max(hi - lo, 1e-9), 0, 1).astype(np.float32)


def _remove_small(mask: np.ndarray, min_size: int) -> np.ndarray:
    lab = measure.label(mask)
    sizes = np.bincount(lab.ravel())
    keep = sizes >= min_size
    keep[0] = False
    return keep[lab]


def segment_classic(img: np.ndarray, *, sigma: float = 1.0, bg_radius: int = 50,
                    min_size: int = 30, split: bool = True, min_distance: int = 7,
                    threshold: float | None = None, clahe: bool = False) -> np.ndarray:
    if clahe:
        img = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply((img * 255).astype(np.uint8)) / 255.0
    work = filters.gaussian(img, sigma) if sigma > 0 else img.copy()
    if bg_radius > 0:
        bg = filters.gaussian(work, bg_radius)
        work = np.clip(work - bg, 0, None)
    if threshold is None:
        if np.ptp(work) == 0:
            return np.zeros(img.shape, dtype=np.int32)
        threshold = filters.threshold_otsu(work)
    t = threshold
    mask = work > t
    mask = _remove_small(mask, min_size)
    mask = ndi.binary_fill_holes(mask)
    if not split:
        return measure.label(mask)
    dist = ndi.distance_transform_edt(mask)
    dist = filters.gaussian(dist, 1)
    peaks = feature.peak_local_max(dist, min_distance=min_distance, labels=measure.label(mask),
                                   exclude_border=False)
    markers = np.zeros(mask.shape, dtype=np.int32)
    markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
    return segmentation.watershed(-dist, markers, mask=mask)


@lru_cache(maxsize=2)
def _cellpose_model(model_path=None):
    try:
        from cellpose import models
    except ImportError as e:
        raise RuntimeError("Cellpose is not installed: pip install cellpose") from e
    if model_path is None:
        return models.CellposeModel(gpu=True)
    if not Path(model_path).exists():
        raise FileNotFoundError(f"Cellpose model not found: {model_path}")
    return models.CellposeModel(gpu=True, pretrained_model=str(model_path))


def segment_cellpose(img: np.ndarray, diameter: float | None = None,
                     model_path=None) -> np.ndarray:
    model = _cellpose_model(None if model_path is None else str(model_path))
    masks, *_ = model.eval(img, diameter=diameter)
    return masks.astype(np.int32)


def measure_objects(labels: np.ndarray, img: np.ndarray, pixel_size: float = 1.0) -> pd.DataFrame:
    props = measure.regionprops_table(
        labels, intensity_image=img,
        properties=("label", "area", "perimeter", "eccentricity", "solidity",
                    "major_axis_length", "minor_axis_length", "centroid",
                    "mean_intensity", "max_intensity"),
    )
    df = pd.DataFrame(props)
    if df.empty:
        return df
    df["circularity"] = (4 * np.pi * df["area"] / df["perimeter"].replace(0, np.nan) ** 2).clip(upper=1)
    df["area_um2"] = df["area"] * pixel_size ** 2
    df = df.rename(columns={"centroid-0": "y", "centroid-1": "x"})
    return df.round(4)


def overlay_rgb(img: np.ndarray, labels: np.ndarray, show_ids: bool = True) -> np.ndarray:
    rgb = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
    for lab, sl in enumerate(ndi.find_objects(labels), start=1):
        if sl is None:
            continue
        y0, x0 = sl[0].start, sl[1].start
        m = np.pad((labels[sl] == lab).astype(np.uint8), 1)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnts = [c + np.array([x0 - 1, y0 - 1]) for c in cnts]
        cv2.drawContours(rgb, cnts, -1, (61, 220, 132), 1)
        if show_ids:
            cy, cx = ndi.center_of_mass(m)
            cv2.putText(rgb, str(lab), (int(cx + x0 - 1) - 6, int(cy + y0 - 1) + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 0), 1, cv2.LINE_AA)
    return rgb


def to_png(img: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray((img * 255).astype(np.uint8)).save(buf, format="PNG")
    return buf.getvalue()
