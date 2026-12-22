import numpy as np
from skimage import draw
from app import analysis, report


def synthetic(n=12, size=256, seed=0):
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size), np.float32)
    centers = []
    while len(centers) < n:
        c = rng.integers(25, size - 25, 2)
        if all(np.hypot(*(c - o)) > 40 for o in centers):
            centers.append(c)
            rr, cc = draw.disk(c, 10, shape=img.shape)
            img[rr, cc] = 0.8
    img += rng.normal(0, 0.03, img.shape)
    return np.clip(img, 0, 1)


def test_count_and_areas():
    img = synthetic()
    labels = analysis.segment_classic(img)
    assert labels.max() == 12
    df = analysis.measure_objects(labels, img, pixel_size=0.5)
    assert abs(df["area"].mean() - np.pi * 100) < 25
    assert np.allclose(df["area_um2"], df["area"] * 0.25)


def test_touching_nuclei_are_split():
    img = np.zeros((100, 100), np.float32)
    for c in ((50, 40), (50, 58)):
        rr, cc = draw.disk(c, 12, shape=img.shape)
        img[rr, cc] = 0.9
    assert analysis.segment_classic(img, bg_radius=0).max() == 2
    assert analysis.segment_classic(img, bg_radius=0, split=False).max() == 1


def test_overlay_and_report():
    img = synthetic()
    labels = analysis.segment_classic(img, clahe=True)
    assert analysis.overlay_rgb(img, labels).shape == (256, 256, 3)
    df = analysis.measure_objects(labels, img)
    assert "mean" in report.summary_table(df).columns
    report.histograms(df)


# extreme images
import io
import tifffile
from PIL import Image


def _png(arr):
    b = io.BytesIO(); Image.fromarray(arr).save(b, format="PNG"); return b.getvalue()


def _tif(arr):
    b = io.BytesIO(); tifffile.imwrite(b, arr); return b.getvalue()


def test_empty_and_uniform_image_give_no_objects():
    img = analysis.load_image(_png(np.zeros((64, 64), np.uint8)), "v.png")
    labels = analysis.segment_classic(img)
    assert labels.max() == 0
    assert analysis.measure_objects(labels, img).empty
    assert analysis.overlay_rgb(img, labels).shape == (64, 64, 3)


def test_loading_formats():
    base = (synthetic() * 255).astype(np.uint8)
    assert analysis.load_image(_png(base), "a.png").shape == (256, 256)
    rgb = np.dstack([base, base // 2, base // 4])
    assert analysis.load_image(_png(rgb), "a.png").shape == (256, 256)
    t16 = analysis.load_image(_tif((synthetic() * 65535).astype(np.uint16)), "a.tif")
    assert t16.shape == (256, 256) and 0 <= t16.min() and t16.max() <= 1
    z = np.stack([base] * 6)  # 6 piani -> proiezione di massimo
    assert analysis.load_image(_tif(z), "z.tif").shape == (256, 256)
    ch = np.stack([base, base])  # 2 canali -> primo canale
    assert analysis.load_image(_tif(ch), "c.tif").shape == (256, 256)


def test_garbage_file_raises():
    import pytest
    with pytest.raises(Exception):
        analysis.load_image(b"ciao", "x.png")


def test_objects_on_border_and_overlay():
    img = np.zeros((80, 80), np.float32)
    rr, cc = draw.disk((0, 0), 15, shape=img.shape); img[rr, cc] = 0.9  
    rr, cc = draw.disk((40, 79), 10, shape=img.shape); img[rr, cc] = 0.9  
    labels = analysis.segment_classic(img, bg_radius=0)
    assert labels.max() == 2
    assert analysis.overlay_rgb(img, labels).shape == (80, 80, 3)


def test_manual_threshold_and_min_size():
    img = synthetic()
    assert analysis.segment_classic(img, threshold=0.99).max() == 0
    assert analysis.segment_classic(img, min_size=1000).max() == 0


def test_metrics_perfect_and_partial():
    from app.metrics import evaluate
    gt = np.zeros((50, 50), np.int32); gt[5:15, 5:15] = 1; gt[30:40, 30:40] = 2
    assert evaluate(gt, gt)["F1"] == 1.0
    pred = gt.copy(); pred[30:40, 30:40] = 0          
    r = evaluate(pred, gt)
    assert (r["TP"], r["FP"], r["FN"]) == (1, 0, 1) and abs(r["recall"] - 0.5) < 1e-9
