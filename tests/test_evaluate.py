import numpy as np
from PIL import Image
from skimage import draw

import evaluate


def _colored_mask():
    
    m = np.zeros((120, 160), np.uint8)
    spec = [((30, 30), 1), ((30, 50), 2),     
            ((30, 120), 1),                    
            ((90, 40), 3), ((90, 60), 1),     
            ((90, 130), 2)]
    for c, v in spec:
        rr, cc = draw.disk(c, 10, shape=m.shape); m[rr, cc] = v
    return m, len(spec)


def test_color_coded_mask_rgba(tmp_path):
    m, n = _colored_mask()
    rgba = np.zeros(m.shape + (4,), np.uint8); rgba[..., 0] = m; rgba[..., 3] = 255
    p = tmp_path / "m.png"; Image.fromarray(rgba).save(p)
    assert evaluate.load_mask(p).max() == n          


def test_instance_and_binary_masks(tmp_path):
    m, n = _colored_mask()
    inst = np.zeros(m.shape, np.uint16)
    for i, c in enumerate([(30, 30), (30, 120), (90, 40), (90, 130)], start=1):
        rr, cc = draw.disk(c, 10, shape=m.shape); inst[rr, cc] = i * 1000
    Image.fromarray(inst).save(tmp_path / "i.png")
    assert evaluate.load_mask(tmp_path / "i.png").max() == 4
    Image.fromarray(((inst > 0) * 255).astype(np.uint8)).save(tmp_path / "b.png")
    assert evaluate.load_mask(tmp_path / "b.png").max() == 4
