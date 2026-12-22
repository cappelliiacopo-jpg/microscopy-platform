import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from app import analysis
from app.dataset import load_mask, pair_files, select_subset


MIN_NUCLEI = 5


def load_arrays(pairs):
    images = [analysis.load_image(ip.read_bytes(), ip.name) for ip, _ in pairs]
    labels = [load_mask(mp) for _, mp in pairs]
    return images, labels


def drop_sparse(images, labels, what):
    keep = [i for i, y in enumerate(labels) if int(y.max()) >= MIN_NUCLEI]
    if len(keep) < len(labels):
        print(f"Dropped {len(labels) - len(keep)} {what} images with fewer than {MIN_NUCLEI} nuclei")
    return [images[i] for i in keep], [labels[i] for i in keep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, type=Path)
    ap.add_argument("--masks", required=True, type=Path)
    ap.add_argument("--metadata", required=True, type=Path, help="folder with the official split files")
    ap.add_argument("--out", type=Path, default=Path("runs"), help="the model is saved in OUT/models/NAME")
    ap.add_argument("--name", default=None)
    ap.add_argument("--n-train", type=int, default=0, help="number of training images (0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--learning-rate", type=float, default=1e-5)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--steps-per-epoch", type=int, default=0,
                    help="images drawn per epoch (0 = one pass over the training set); a fixed value gives "
                         "the same number of updates whatever the training set size")
    a = ap.parse_args()

    pairs, n_im, n_mk = pair_files(a.images, a.masks)
    print(f"Images: {n_im} | masks: {n_mk} | paired by name: {len(pairs)}")
    train_pairs = select_subset(pairs, a.metadata, "training")
    val_pairs = select_subset(pairs, a.metadata, "validation")
    try:
        from cellpose import models, train
    except ImportError as e:
        raise SystemExit("Cellpose is not installed: pip install cellpose") from e

    train_x, train_y = load_arrays(train_pairs)
    val_x, val_y = load_arrays(val_pairs)
    train_x, train_y = drop_sparse(train_x, train_y, "training")
    val_x, val_y = drop_sparse(val_x, val_y, "validation")
    if not train_x:
        raise SystemExit("No usable training image.")
    if a.n_train and a.n_train < len(train_x):
        idx = sorted(np.random.default_rng(a.seed).permutation(len(train_x))[:a.n_train])
        train_x, train_y = [train_x[i] for i in idx], [train_y[i] for i in idx]
    print(f"Training images: {len(train_x)} | validation images: {len(val_x)}")
    print(f"Training nuclei: {sum(int(y.max()) for y in train_y)} | "
          f"validation nuclei: {sum(int(y.max()) for y in val_y)}")

    model = models.CellposeModel(gpu=True)
    print(f"Device: {model.device}")
    name = a.name or f"nuclei_n{len(train_x)}_seed{a.seed}"
    a.out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    model_path, train_losses, val_losses = train.train_seg(
        model.net,
        train_data=train_x, train_labels=train_y,
        test_data=val_x or None, test_labels=val_y or None,
        learning_rate=a.learning_rate, weight_decay=a.weight_decay,
        n_epochs=a.epochs, batch_size=1,
        nimg_per_epoch=a.steps_per_epoch or None,
        save_path=str(a.out), model_name=name,
    )

    losses = pd.DataFrame({"epoch": np.arange(len(train_losses)), "train_loss": train_losses,
                           "validation_loss": val_losses})
    losses_path = a.out / f"{name}_losses.csv"
    losses.to_csv(losses_path, index=False)
    print(f"Training time: {(time.time() - t0) / 60:.1f} min")
    print(f"Model saved to: {model_path}")
    print(f"Losses saved to: {losses_path} (validation loss is only computed every 10 epochs, 0 elsewhere)")


if __name__ == "__main__":
    main()
