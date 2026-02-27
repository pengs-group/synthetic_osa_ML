#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Plot epoch tuning results (mean ± SD) and save as SVG.

Expected columns (case-insensitive):
- epochs
- pr_auc_mean, pr_auc_sd
- roc_auc_mean, roc_auc_sd

Example:
python plot_ctgan_epoch_tuning.py \
  --input summary_ctgan.csv \
  --outdir figures \
  --prefix ctgan_epoch_tuning \
  --logx
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def _lower_cols(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    return df


def _infer_sep(path: str) -> str:
    # Simple heuristic: .tsv/.txt -> tab; otherwise comma
    ext = Path(path).suffix.lower()
    return "\t" if ext in {".tsv", ".txt"} else ","


def _require_cols(df: pd.DataFrame, cols: list[str]) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing columns: {missing}\n"
            f"Found columns: {list(df.columns)}\n"
            "Please ensure your file has the expected headers."
        )


def make_pub_plot(
    x: np.ndarray,
    y: np.ndarray,
    yerr: np.ndarray,
    xlabel: str,
    ylabel: str,
    title: str,
    outpath: str,
    logx: bool = True,
    annotate: bool = False,
    dpi: int = 300,
) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.0))

    ax.errorbar(
        x,
        y,
        yerr=yerr,
        fmt="o-",
        capsize=4,
        linewidth=1.6,
        markersize=5.5,
        markeredgewidth=0.0,
    )

    if logx:
        ax.set_xscale("log")

    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=12, pad=10)

    # Clean-ish publication style without extra deps
    ax.grid(True, which="major", linestyle="--", linewidth=0.6, alpha=0.55)
    ax.grid(True, which="minor", linestyle=":", linewidth=0.4, alpha=0.35)
    ax.tick_params(axis="both", labelsize=10)

    # Optional point labels
    if annotate:
        for xi, yi in zip(x, y):
            ax.annotate(
                f"{int(xi)}",
                (xi, yi),
                textcoords="offset points",
                xytext=(0, 6),
                ha="center",
                fontsize=9,
            )

    fig.tight_layout()
    # SVG doesn't use dpi, but keep it in case you later add PNG export
    fig.savefig(outpath, format="svg", dpi=dpi)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Path to summary CSV/TSV.")
    ap.add_argument("--outdir", default=".", help="Output directory.")
    ap.add_argument("--prefix", default="ctgan_epoch_tuning", help="Output filename prefix.")
    ap.add_argument("--logx", action="store_true", help="Use log scale on x-axis (epochs).")
    ap.add_argument("--no-logx", dest="logx", action="store_false", help="Disable log scale.")
    ap.set_defaults(logx=True)
    ap.add_argument("--annotate", action="store_true", help="Annotate points with epoch values.")
    ap.add_argument("--title-prefix", default="CTGAN tuning", help="Title prefix.")
    args = ap.parse_args()

    inpath = args.input
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    sep = _infer_sep(inpath)
    df = pd.read_csv(inpath, sep=sep)
    df = _lower_cols(df)

    req = ["epochs", "pr_auc_mean", "pr_auc_sd", "roc_auc_mean", "roc_auc_sd"]
    _require_cols(df, req)

    # sort by epochs
    df = df.sort_values("epochs").reset_index(drop=True)

    epochs = df["epochs"].to_numpy()
    pr_mean = df["pr_auc_mean"].to_numpy()
    pr_sd = df["pr_auc_sd"].to_numpy()
    roc_mean = df["roc_auc_mean"].to_numpy()
    roc_sd = df["roc_auc_sd"].to_numpy()

    pr_out = outdir / f"{args.prefix}_pr_auc_vs_epochs.svg"
    roc_out = outdir / f"{args.prefix}_roc_auc_vs_epochs.svg"

    make_pub_plot(
        x=epochs,
        y=pr_mean,
        yerr=pr_sd,
        xlabel="Epochs" + (" (log scale)" if args.logx else ""),
        ylabel="PR AUC (mean ± SD)",
        title=f"{args.title_prefix}: PR AUC vs epochs",
        outpath=str(pr_out),
        logx=args.logx,
        annotate=args.annotate,
    )

    make_pub_plot(
        x=epochs,
        y=roc_mean,
        yerr=roc_sd,
        xlabel="Epochs" + (" (log scale)" if args.logx else ""),
        ylabel="ROC AUC (mean ± SD)",
        title=f"{args.title_prefix}: ROC AUC vs epochs",
        outpath=str(roc_out),
        logx=args.logx,
        annotate=args.annotate,
    )

    print("Saved:")
    print(f"  {pr_out}")
    print(f"  {roc_out}")


if __name__ == "__main__":
    main()