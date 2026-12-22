import re
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image
from skimage import measure

EXTS = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}
SUBSET_KEYS = {"training": "train", "validation": "val", "test": "test"}


def _split_components(m: np.ndarray) -> np.ndarray:
    vals = np.unique(m)
    comp = np.zeros(m.shape, dtype=np.int32)
    nxt = 1
    for v in vals[vals != 0]:
        mask = m == v
        cc, n = measure.label(mask, connectivity=1, return_num=True)
        comp[mask] = cc[mask] + (nxt - 1)
        nxt += n
    return comp


def load_mask(path: Path) -> np.ndarray:
    if path.suffix.lower() in (".tif", ".tiff"):
        m = tifffile.imread(path)
    else:
        m = np.array(Image.open(path))
    m = np.squeeze(m)
    if m.ndim == 3:
        rgb = m[..., :3].astype(np.uint32)
        m = (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]
    return _split_components(m)


def _index(folder: Path) -> dict:
    out = {}
    for p in sorted(Path(folder).rglob("*")):
        if p.is_file() and p.suffix.lower() in EXTS and not p.name.startswith(("._", ".")):
            out.setdefault(p.stem.lower(), p)
    return out


def pair_files(images: Path, masks: Path):
    ims, mks = _index(images), _index(masks)
    common = sorted(set(ims) & set(mks))
    return [(ims[k], mks[k]) for k in common], len(ims), len(mks)


def read_split_names(metadata: Path, subset: str) -> set:
    if subset not in SUBSET_KEYS:
        raise ValueError(f"subset must be one of {sorted(SUBSET_KEYS)}")
    key = SUBSET_KEYS[subset]
    files = [p for p in sorted(Path(metadata).rglob("*")) if p.is_file() and not p.name.startswith(".")]
    matches = [p for p in files if key in p.stem.lower()]
    if len(matches) != 1:
        found = ", ".join(p.name for p in files) or "no files"
        raise ValueError(
            f"Expected exactly one file for the '{subset}' split in {metadata} (looking for '{key}' in the "
            f"file name), found {len(matches)}. Files in the folder: {found}"
        )
    names = set()
    for line in matches[0].read_text(errors="ignore").splitlines():
        token = re.split(r"[\s,;]+", line.strip())[0] if line.strip() else ""
        if token:
            names.add(Path(token).stem.lower())
    return names


def select_subset(pairs, metadata: Path, subset: str):
    names = read_split_names(metadata, subset)
    chosen = [p for p in pairs if p[0].stem.lower() in names]
    if not chosen:
        raise ValueError(
            f"No image matches the '{subset}' list ({len(names)} names read). Check that the names in the "
            "metadata file match the image file names."
        )
    return chosen
