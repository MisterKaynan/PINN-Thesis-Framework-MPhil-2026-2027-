#!/usr/bin/env python3
"""Paired degradation metrics; primary and secondary outputs remain separate.

Output handling: the paired-gap table and its ensemble-spread companion are
never replaced unless --overwrite is passed, in which case each previous file
is copied to <name>.bak first. --dry-run reports the planned writes and exits.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from io_utils import OutputExistsError, OutputPolicy, add_output_args

KEY = ["country", "method", "origin", "seed"]

def load_grid(path, country=None, allow_legacy_italy=True):
    df = pd.read_csv(path)
    required = {"method", "regime", "origin", "seed", "mase"}
    if not required.issubset(df):
        raise ValueError(f"{path}: missing {sorted(required-set(df))}")
    if "country" not in df:
        if country is None:
            raise ValueError(f"{path}: country column required")
        df["country"] = country
    if df.country.isna().any():
        raise ValueError(f"{path}: missing country labels")
    if allow_legacy_italy and country in {"italy_primary", "italy_secondary"} and set(df.country) == {"italy"}:
        print(f"EXPLICIT legacy migration: {path}: italy -> {country}")
        df["country"] = country
    allowed = {country} if country else {"italy_primary", "italy_secondary"}
    if not set(df.country).issubset(allowed):
        raise ValueError(f"{path}: unexpected labels {set(df.country)-allowed}")
    df = df[df.method.astype(str).str.startswith("pinn")].copy()
    if df.empty:
        raise ValueError(f"{path}: no PINN results")
    for c in ["origin", "seed", "mase"]:
        df[c] = pd.to_numeric(df[c], errors="raise")
        if not np.isfinite(df[c]).all():
            raise ValueError(f"{path}: non-finite {c}")
    if (df.mase < 0).any():
        raise ValueError("Negative MASE")
    if df.duplicated(KEY+["regime"]).any():
        raise ValueError(f"{path}: duplicate fit keys; select a single experiment/run, do not silently average")
    return df

def compute_mase_gap(df, dense_regime="daily"):
    df = df[df.method.astype(str).str.startswith("pinn")].copy()
    if df.duplicated(KEY+["regime"]).any():
        raise ValueError("Duplicate fits in metrics input")
    dense = df[df.regime == dense_regime][KEY+["mase"]].rename(columns={"mase":"mase_dense"})
    sparse = df[df.regime != dense_regime][KEY+["regime", "mase"]].rename(columns={"mase":"mase_sparse"})
    joined = sparse.merge(dense, on=KEY, how="left", validate="many_to_one", indicator=True)
    missing = int((joined._merge != "both").sum())
    if missing:
        print(f"WARNING: {missing} sparse fits have no matching daily fit; excluded")
    joined = joined[joined._merge == "both"].drop(columns="_merge")
    joined["mase_gap"] = joined.mase_sparse - joined.mase_dense
    joined["mase_gap_pct"] = 100*joined.mase_gap / joined.mase_dense.where(joined.mase_dense > 0)
    if (joined.mase_dense == 0).any():
        print("WARNING: daily MASE zero; percentage gap undefined, absolute gap retained")
    return joined

def compute_ensemble_spread(df):
    out = df.groupby(["country","method","regime","origin"]).mase.agg(
        median="median", q25=lambda x:x.quantile(.25), q75=lambda x:x.quantile(.75), n_seeds="count").reset_index()
    out["iqr"] = out.q75-out.q25
    return out

def write_metrics(df, path, policy: OutputPolicy, dry_run_label="metrics"):
    """Write the paired-gap table and its spread companion under one policy.

    Both files are checked before either is written, so a refused overwrite
    cannot leave a new gap table beside a stale spread table.
    """
    path = Path(path)
    spread_path = path.with_name(path.stem + "_spread.csv")
    policy.preflight([path, spread_path], dry_run_label)

    gap = mase_gap_by_country(df)
    policy.write_csv(gap, path, index=False)
    policy.write_csv(mase_gap_by_country(df), spread_path, index=False)
    return gap

# Dense (reference) regime label for each country's PINN fits.
DENSE_REGIME = {"ghana": "daily", "italy_primary": "daily", "italy_secondary": "daily"}


def mase_gap_by_country(df, dense_regimes=None):
    """Compute paired gaps country by country, since regime vocabularies differ."""
    dense_regimes = dense_regimes or DENSE_REGIME
    parts = []
    for country, group in df.groupby("country", sort=False):
        dense_label = dense_regimes.get(country)
        if dense_label is None:
            raise ValueError(f"No dense regime configured for '{country}'")
        if dense_label not in set(group.regime):
            raise ValueError(
                f"{country}: dense regime '{dense_label}' absent; "
                f"found {sorted(set(group.regime))}"
            )
        gap = compute_mase_gap(group, dense_label)
        if gap.empty:
            raise ValueError(f"{country}: no paired dense/sparse fits produced")
        parts.append(gap)
    return pd.concat(parts, ignore_index=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--grid",required=True,type=Path)
    ap.add_argument("--italy-grid",required=True,type=Path)
    ap.add_argument("--out",required=True,type=Path)
    ap.add_argument("--include-secondary",action="store_true")
    add_output_args(ap)
    a=ap.parse_args()
    policy=OutputPolicy.from_args(a)

    gh=load_grid(a.grid,"ghana"); it=load_grid(a.italy_grid)
    primary=it[it.country=="italy_primary"]
    if primary.empty: raise ValueError("No Italy primary fits supplied")

    # Check every requested output before computing or writing anything.
    requested=[a.out]
    if a.include_secondary:
        requested.append(a.out.with_name(a.out.stem+"_secondary_robustness.csv"))
    policy.preflight(
        [p for out in requested for p in (out, out.with_name(out.stem+"_spread.csv"))],
        "equity metrics output",
    )

    write_metrics(pd.concat([gh,primary],ignore_index=True),a.out,policy,"primary metrics")

    sec=it[it.country=="italy_secondary"]
    if a.include_secondary:
        if sec.empty: raise ValueError("--include-secondary requested but no secondary fits supplied")
        secondary_out=a.out.with_name(a.out.stem+"_secondary_robustness.csv")
        write_metrics(sec,secondary_out,policy,"secondary metrics")
    elif not sec.empty: print("Secondary rows excluded from primary comparison")

    if policy.dry_run:
        print("\ndry-run: nothing written.")

if __name__=="__main__":
    try:
        main()
    except OutputExistsError as exc:
        # An existing output without --overwrite is an expected refusal, not a
        # crash: report it plainly and exit non-zero for the runner.
        raise SystemExit(f"error: {exc}")
