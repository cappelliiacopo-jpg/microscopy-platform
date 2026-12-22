
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

SUMMARY_COLS = ["area_um2", "circularity", "eccentricity", "solidity", "mean_intensity"]


def summary_table(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in SUMMARY_COLS if c in df]
    return df[cols].agg(["count", "mean", "median", "std", "min", "max"]).T.round(3)


def histograms(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3), facecolor="#0a0f0a")
    for ax, (col, title) in zip(axes, [("area_um2", "Area (µm²)"),
                                       ("circularity", "Circularity"),
                                       ("mean_intensity", "Mean intensity")]):
        ax.hist(df[col].dropna(), bins=20, color="#2e8b57", edgecolor="#0a0f0a")
        ax.set_title(title, color="#7bd88f")
        ax.set_facecolor("#0f1c13")
        ax.tick_params(colors="#9fbfa8")
        for side in ax.spines.values():
            side.set_color("#1e5631")
    fig.tight_layout()
    return fig


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode()
