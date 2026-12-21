"""Shared grid loading so every consumer applies the same key rules."""
import pandas as pd

BASELINES = ("persistence", "moving_avg_7", "classical_sir")
KEY_COLS = ["country", "method", "regime", "origin", "seed"]



def load_grid(path):
    df = pd.read_csv(path)
    metric_cols = [c for c in ("mase", "mae", "rmse") if c in df.columns]
    base = df[df["method"].isin(BASELINES)]
    spread = base.groupby(["method", "origin", "seed"])[metric_cols].nunique()
    if (spread > 1).any().any():
        raise ValueError("baselines differ across arms; arms are not comparable")
    df = df.drop_duplicates(KEY_COLS)
    dup = df[df.duplicated(KEY_COLS, keep=False)]
    if len(dup):
        raise ValueError(f"duplicate fit keys: {dup[KEY_COLS].head(5).to_dict('records')}")
    return df