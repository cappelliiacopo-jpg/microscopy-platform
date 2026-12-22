import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile
from PIL import Image
from skimage import draw

import evaluate
import train_cellpose
from app import analysis
from app.dataset import pair_files, read_split_names, select_subset


def make_dataset(root, n=6, sparse=()):
    (root / "images").mkdir()
    (root / "masks").mkdir()
    (root / "metadata").mkdir()
    names = []
    for k in range(n):
        rng = np.random.default_rng(k)
        img = np.zeros((96, 96), np.float32)
        lab = np.zeros((96, 96, 4), np.uint8)
        lab[..., 3] = 255
        centers = [(20, 20), (20, 38), (60, 60), (75, 20), (30, 75)]
        if k in sparse:
            centers = centers[:2]
        for i, c in enumerate(centers):
            rr, cc = draw.disk(c, 8, shape=img.shape)
            img[rr, cc] = 0.8
            lab[rr, cc, 0] = [1, 2, 1, 1, 2][i]
        img += rng.normal(0, 0.02, img.shape)
        name = f"IXM_{k}"
        names.append(name)
        tifffile.imwrite(root / "images" / f"{name}.tif", (np.clip(img, 0, 1) * 3000).astype("uint16"))
        Image.fromarray(lab).save(root / "masks" / f"{name}.png")
    (root / "metadata" / "training.txt").write_text("\n".join(f"{n}.tif" for n in names[:3]) + "\n")
    (root / "metadata" / "validation.txt").write_text("\n".join(f"{n}.png" for n in names[3:5]) + "\n")
    (root / "metadata" / "test.txt").write_text(names[5] + "\n")
    return names


def test_pairs_and_split(tmp_path):
    names = make_dataset(tmp_path)
    pairs, n_im, n_mk = pair_files(tmp_path / "images", tmp_path / "masks")
    assert (len(pairs), n_im, n_mk) == (6, 6, 6)
    for subset, expected in (("training", names[:3]), ("validation", names[3:5]), ("test", names[5:])):
        chosen = select_subset(pairs, tmp_path / "metadata", subset)
        assert sorted(p[0].stem for p in chosen) == sorted(expected)


def test_split_errors(tmp_path):
    make_dataset(tmp_path)
    (tmp_path / "metadata" / "test_copy.txt").write_text("x\n")
    with pytest.raises(ValueError):
        read_split_names(tmp_path / "metadata", "test")
    (tmp_path / "metadata" / "training.txt").write_text("unknown_name\n")
    pairs, _, _ = pair_files(tmp_path / "images", tmp_path / "masks")
    with pytest.raises(ValueError):
        select_subset(pairs, tmp_path / "metadata", "training")


def test_evaluate_on_subset_with_extra_iou(tmp_path, monkeypatch):
    make_dataset(tmp_path)
    out = tmp_path / "res.csv"
    monkeypatch.setattr(sys, "argv", [
        "evaluate.py", "--images", str(tmp_path / "images"), "--masks", str(tmp_path / "masks"),
        "--metadata", str(tmp_path / "metadata"), "--subset", "test", "--bg-radius", "0", "--out", str(out)])
    evaluate.main()
    df = pd.read_csv(out)
    assert list(df["file"]) == ["IXM_5.tif"]
    assert {"F1", "F1@0.75", "F1@0.9"} <= set(df.columns)
    assert df["n_gt"].iloc[0] == 5


def test_model_option_requires_cellpose_engine(tmp_path, monkeypatch):
    make_dataset(tmp_path)
    monkeypatch.setattr(sys, "argv", [
        "evaluate.py", "--images", str(tmp_path / "images"), "--masks", str(tmp_path / "masks"),
        "--model", str(tmp_path / "m"), "--out", str(tmp_path / "o.csv")])
    with pytest.raises(SystemExit):
        evaluate.main()


def install_fake_cellpose(monkeypatch, calls):
    class FakeModel:
        device = "cpu"
        net = object()

        def __init__(self, gpu=False, pretrained_model=None):
            calls["init"] = {"gpu": gpu, "pretrained_model": pretrained_model}

    def train_seg(net, **kw):
        calls["train"] = kw
        n = kw["n_epochs"]
        (Path(kw["save_path"]) / "models").mkdir(exist_ok=True)
        return str(Path(kw["save_path"]) / "models" / kw["model_name"]), np.arange(n, dtype=float), np.zeros(n)

    cellpose = types.ModuleType("cellpose")
    models = types.ModuleType("cellpose.models")
    train = types.ModuleType("cellpose.train")
    models.CellposeModel = FakeModel
    train.train_seg = train_seg
    cellpose.models, cellpose.train = models, train
    monkeypatch.setitem(sys.modules, "cellpose", cellpose)
    monkeypatch.setitem(sys.modules, "cellpose.models", models)
    monkeypatch.setitem(sys.modules, "cellpose.train", train)


def test_train_script_data_flow(tmp_path, monkeypatch):
    make_dataset(tmp_path)
    calls = {}
    install_fake_cellpose(monkeypatch, calls)
    monkeypatch.setattr(sys, "argv", [
        "train_cellpose.py", "--images", str(tmp_path / "images"), "--masks", str(tmp_path / "masks"),
        "--metadata", str(tmp_path / "metadata"), "--out", str(tmp_path / "runs"),
        "--n-train", "2", "--epochs", "4", "--steps-per-epoch", "8", "--name", "demo"])
    train_cellpose.main()
    kw = calls["train"]
    assert len(kw["train_data"]) == 2 and len(kw["train_labels"]) == 2
    assert len(kw["test_data"]) == 2 and len(kw["test_labels"]) == 2
    assert all(y.dtype == np.int32 and y.max() == 5 for y in kw["train_labels"] + kw["test_labels"])
    assert all(x.dtype == np.float32 and 0 <= x.min() and x.max() <= 1 for x in kw["train_data"])
    assert kw["n_epochs"] == 4 and kw["nimg_per_epoch"] == 8 and kw["model_name"] == "demo"
    assert kw["learning_rate"] == 1e-5 and kw["weight_decay"] == 0.1
    assert (tmp_path / "runs" / "demo_losses.csv").exists()


def test_missing_custom_model_is_an_error_not_a_silent_fallback(tmp_path, monkeypatch):
    install_fake_cellpose(monkeypatch, {})
    analysis._cellpose_model.cache_clear()
    with pytest.raises(FileNotFoundError):
        analysis.segment_cellpose(np.zeros((8, 8), np.float32), model_path=tmp_path / "missing")
    analysis._cellpose_model.cache_clear()


def test_images_with_too_few_nuclei_are_dropped(tmp_path, monkeypatch, capsys):
    make_dataset(tmp_path, sparse=(1, 4))
    calls = {}
    install_fake_cellpose(monkeypatch, calls)
    monkeypatch.setattr(sys, "argv", [
        "train_cellpose.py", "--images", str(tmp_path / "images"), "--masks", str(tmp_path / "masks"),
        "--metadata", str(tmp_path / "metadata"), "--out", str(tmp_path / "new" / "runs"),
        "--epochs", "2", "--name", "sparse"])
    train_cellpose.main()
    kw = calls["train"]
    assert len(kw["train_data"]) == 2
    assert len(kw["test_data"]) == 1
    assert all(int(y.max()) >= 5 for y in kw["train_labels"] + kw["test_labels"])
    assert "Dropped 1 training images" in capsys.readouterr().out
    assert (tmp_path / "new" / "runs" / "sparse_losses.csv").exists()


def test_nested_training_subsets(tmp_path, monkeypatch):
    make_dataset(tmp_path)
    sizes = {}
    for n in (1, 2):
        calls = {}
        install_fake_cellpose(monkeypatch, calls)
        monkeypatch.setattr(sys, "argv", [
            "train_cellpose.py", "--images", str(tmp_path / "images"), "--masks", str(tmp_path / "masks"),
            "--metadata", str(tmp_path / "metadata"), "--out", str(tmp_path / "runs"),
            "--n-train", str(n), "--epochs", "1", "--name", f"n{n}"])
        train_cellpose.main()
        sizes[n] = [x.tobytes() for x in calls["train"]["train_data"]]
    assert len(sizes[1]) == 1 and len(sizes[2]) == 2
    assert sizes[1][0] in sizes[2]
