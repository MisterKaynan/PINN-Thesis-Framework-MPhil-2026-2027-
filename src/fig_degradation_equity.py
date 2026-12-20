#!/usr/bin/env python3
"""Run-scoped degradation plots and paired daily-relative gaps.

Output handling: the default behaviour is still to write into a NEW/empty
--outdir, so stale plots cannot survive a failed rerun. Passing --overwrite
lifts that restriction deliberately: the directory may then be reused and each
previous file is copied to <name>.bak before replacement. --dry-run reports the
planned figures and tables without writing or rendering anything.
"""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from equity_metrics import load_grid, write_metrics
from io_utils import OutputPolicy, add_output_args

ORDER=["daily","weekly","mask","sparse20","sparse30","sparse40"]
COLORS={"ghana":"#2c5f8a","italy_primary":"#2c8a5f","italy_secondary":"#8a2c5f"}

def draw(df, out, label, policy):
    methods=sorted(df.method.unique())

    # Check every file this label will produce before rendering the first one.
    policy.preflight(
        [out/f"{label}_paired_gaps.csv",
         out/f"{label}_paired_gaps_spread.csv",
         out/f"fig_degradation_{label}.png",
         out/f"fig_equity_{label}.png",
         out/f"{label}_degradation_data.csv"],
        f"{label} figure/table",
    )

    gaps=write_metrics(df,out/f"{label}_paired_gaps.csv",policy,f"{label} paired gaps")
    for metric in ["degradation","equity"]:
        fig,axes=plt.subplots(1,len(methods),figsize=(6*len(methods),4.8),squeeze=False)
        for ax,method in zip(axes[0],methods):
            subset=df[df.method==method]
            regimes=[r for r in ORDER if r in set(subset.regime) and (metric=="degradation" or r!="daily")]
            regimes+=sorted(set(subset.regime)-set(ORDER))
            if not regimes:
                ax.text(.5,.5,"No sparse regimes",ha="center",transform=ax.transAxes)
            for country in sorted(subset.country.unique()):
                if metric=="degradation":
                    rows=subset[subset.country==country]
                    values=[rows.loc[rows.regime==r,"mase"].median() for r in regimes]
                    ax.plot(range(len(regimes)),values,marker="o",label=country,color=COLORS[country])
                else:
                    rows=gaps[(gaps.method==method)&(gaps.country==country)]
                    stats=rows.groupby("regime").mase_gap_pct.agg(["median","count"])
                    countries=sorted(subset.country.unique()); i=countries.index(country); width=.8/len(countries)
                    values=[stats.loc[r,"median"] if r in stats.index else np.nan for r in regimes]
                    ax.bar(np.arange(len(regimes))-.4+width*(i+.5),values,width,label=country,color=COLORS[country])
            ax.set_xticks(range(len(regimes)),regimes,rotation=30)
            ax.set_title(method)
            ax.set_ylabel("Median MASE" if metric=="degradation" else "Median paired MASE gap vs daily (%)")
            ax.axhline(0,color="grey",lw=.7)
            ax.spines[["top","right"]].set_visible(False)
            ax.legend(fontsize=8,frameon=False)
        title="Ghana vs Italy PRIMARY" if label=="primary" else "Italy SECONDARY: robustness only, not cross-country equity"
        fig.suptitle(title)
        fig.tight_layout()
        policy.save_figure(fig,out/f"fig_{metric}_{label}.png",dpi=160)
        plt.close(fig)
    degradation=df.groupby(["country","method","regime"]).mase.agg(["median","count"])
    policy.write_csv(degradation,out/f"{label}_degradation_data.csv")

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ghana",required=True,nargs="+",type=Path)
    ap.add_argument("--italy-primary",required=True,nargs="+",type=Path)
    ap.add_argument("--italy-secondary",nargs="+",type=Path,default=[])
    ap.add_argument("--outdir",required=True,type=Path)
    ap.add_argument("--allow-legacy-italy-label",action="store_true",help="Explicitly assign legacy italy rows to the arm specified by each input flag")
    add_output_args(ap)
    a=ap.parse_args()
    policy=OutputPolicy.from_args(a)

    paths={"ghana":a.ghana,"italy_primary":a.italy_primary,"italy_secondary":a.italy_secondary}
    frames={}
    provenance={}
    for country,files in paths.items():
        if not files: continue
        df=pd.concat([load_grid(p,country,a.allow_legacy_italy_label) for p in files],ignore_index=True)
        if df.duplicated(["country","method","origin","seed","regime"]).any():
            raise ValueError(f"{country}: overlapping fit keys across input files")
        frames[country]=df
        provenance[country]=[{"path":str(p.resolve()),"sha256":hashlib.sha256(p.read_bytes()).hexdigest()} for p in files]
        print(df.groupby(["country","method","regime"]).size().to_string())

    # Reusing a populated directory is an explicit decision, not a default:
    # --overwrite must be passed, and previous files are backed up on write.
    try:
        policy.ensure_dir(a.outdir,require_empty=True)
    except OSError as exc:
        ap.error(str(exc))

    draw(pd.concat([frames["ghana"],frames["italy_primary"]],ignore_index=True),a.outdir,"primary",policy)
    if "italy_secondary" in frames:
        draw(frames["italy_secondary"],a.outdir,"secondary",policy)
    policy.write_json(provenance,a.outdir/"inputs.json")

    if policy.dry_run:
        print("\ndry-run: nothing written.")

if __name__=="__main__": main()
