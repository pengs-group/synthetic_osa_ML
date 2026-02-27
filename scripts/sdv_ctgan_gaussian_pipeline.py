#!/usr/bin/env python3
# -*- coding: utf-8 -*-


"""
SDV pipeline for CTGAN vs GaussianCopula with:
- real train/dev/test split (test locked)
- optional CTGAN epochs tuning on dev via downstream proxy utility
- conditional sampling to control total N and case fraction (outcome included)
- save synthesizer + synthetic dataset

Docs:
- CTGANSynthesizer (epochs supported).  https://docs.sdv.dev/sdv/single-table-data/modeling/synthesizers/ctgansynthesizer
- GaussianCopulaSynthesizer.            https://docs.sdv.dev/sdv/single-table-data/modeling/synthesizers/gaussiancopulasynthesizer
- Conditional sampling (Condition + sample_from_conditions).
  https://docs.sdv.dev/sdv/single-table-data/sampling/conditional-sampling

Install:
  pip install pandas numpy scikit-learn sdv

Example:
  python sdv_ctgan_gc_pipeline.py \
    --input_csv data.csv --target outcome --out_dir out_ctgan \
    --synth CTGAN --tune_epochs --epochs_grid 50,100,200 \
    --metric pr_auc --syn_n 50000 --case_frac 0.2 --save_splits

  python sdv_ctgan_gc_pipeline.py \
    --input_csv data.csv --target outcome --out_dir out_gc \
    --synth GaussianCopula --syn_n 50000 --case_frac 0.2 --save_splits
"""

from __future__ import annotations

import random

import argparse
import json
import os
from dataclasses import dataclass, asdict
from typing import Dict, Any, Optional, Tuple, List

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression


@dataclass
class Config:
    input_csv: str
    target: str
    out_dir: str

    # splits
    test_size: float = 0.10
    dev_within_trainval: float = 0.20
    seed: int = 42

    # synthesizer
    synth: str = "CTGAN"  # CTGAN or GaussianCopula
    synth_params: Optional[str] = None  # JSON string or path

    # tuning (CTGAN only)
    tune_epochs: bool = False
    epochs_grid: Tuple[int, ...] = (50, 100, 200, 300)
    metric: str = "pr_auc"  # pr_auc or roc_auc
    tune_syn_n: int = 0  # 0 => auto (min(2x train, syn_n))

    # conditional sampling request
    syn_n: int = 10000
    case_frac: float = 0.5
    batch_size: Optional[int] = None
    max_tries_per_batch: int = 200

    save_splits: bool = False


def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def read_json_maybe_path(s: Optional[str]) -> Dict[str, Any]:
    if not s:
        return {}
    s = s.strip()
    if os.path.isfile(s):
        with open(s, "r", encoding="utf-8") as f:
            return json.load(f)
    return json.loads(s)


def coerce_binary(df: pd.DataFrame, target: str) -> pd.DataFrame:
    y = df[target]
    if y.dtype == bool:
        df[target] = y.astype(int)
        return df

    uniq = sorted(pd.unique(y.dropna()))
    if set(uniq) == {0, 1}:
        df[target] = y.astype(int)
        return df

    if len(uniq) == 2:
        mapping = {uniq[0]: 0, uniq[1]: 1}
        df[target] = y.map(mapping).astype(int)
        return df

    raise ValueError(f"Target must be binary. Got unique values: {uniq}")


def split_train_dev_test(
    df: pd.DataFrame,
    target: str,
    test_size: float,
    dev_within_trainval: float,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    y = df[target].astype(int).values
    idx = np.arange(len(df))

    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    trainval_idx, test_idx = next(sss1.split(idx, y))
    trainval = df.iloc[trainval_idx].reset_index(drop=True)
    test = df.iloc[test_idx].reset_index(drop=True)

    y_tv = trainval[target].astype(int).values
    idx2 = np.arange(len(trainval))
    sss2 = StratifiedShuffleSplit(
        n_splits=1, test_size=dev_within_trainval, random_state=seed + 1
    )
    train_idx, dev_idx = next(sss2.split(idx2, y_tv))
    train = trainval.iloc[train_idx].reset_index(drop=True)
    dev = trainval.iloc[dev_idx].reset_index(drop=True)

    return train, dev, test


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]

    num_tf = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    cat_tf = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[("num", num_tf, num_cols), ("cat", cat_tf, cat_cols)],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def proxy_score(train_df: pd.DataFrame, dev_df: pd.DataFrame, target: str) -> Dict[str, float]:
    X_tr = train_df.drop(columns=[target])
    y_tr = train_df[target].astype(int).values
    X_de = dev_df.drop(columns=[target])
    y_de = dev_df[target].astype(int).values

    pre = build_preprocessor(X_tr)
    clf = LogisticRegression(max_iter=5000, class_weight="balanced", solver="lbfgs")
    model = Pipeline([("pre", pre), ("clf", clf)])
    model.fit(X_tr, y_tr)

    p = model.predict_proba(X_de)[:, 1]
    return {
        "pr_auc": float(average_precision_score(y_de, p)),
        "roc_auc": float(roc_auc_score(y_de, p)),
    }


def make_metadata(df: pd.DataFrame):
    from sdv.metadata import SingleTableMetadata
    md = SingleTableMetadata()
    md.detect_from_dataframe(df)
    return md


def make_synth(synth_name: str, metadata, params: Dict[str, Any]):
    synth_name = synth_name.lower()
    if synth_name == "ctgan":
        from sdv.single_table import CTGANSynthesizer
        return CTGANSynthesizer(metadata, **params)
    if synth_name in ("gaussiancopula", "gaussiancopulasynthesizer"):
        from sdv.single_table import GaussianCopulaSynthesizer
        return GaussianCopulaSynthesizer(metadata, **params)
    raise ValueError("synth must be CTGAN or GaussianCopula")


def conditional_sample(
    synthesizer,
    target: str,
    total_n: int,
    case_frac: float,
    batch_size: Optional[int],
    max_tries_per_batch: int,
) -> pd.DataFrame:
    from sdv.sampling import Condition

    if not (0.0 <= case_frac <= 1.0):
        raise ValueError("case_frac must be in [0,1].")

    n_case = int(round(total_n * case_frac))
    n_ctrl = total_n - n_case

    conditions: List[Condition] = []
    if n_case > 0:
        conditions.append(Condition(num_rows=n_case, column_values={target: 1}))
    if n_ctrl > 0:
        conditions.append(Condition(num_rows=n_ctrl, column_values={target: 0}))

    kwargs = dict(
        conditions=conditions,
        max_tries_per_batch=max_tries_per_batch,
    )
    if batch_size is not None:
        kwargs["batch_size"] = int(batch_size)

    syn = synthesizer.sample_from_conditions(**kwargs)

    if len(syn) != total_n:
        raise RuntimeError(
            f"Returned {len(syn)} rows, expected {total_n}. "
            f"Increase max_tries_per_batch / batch_size, or relax rare conditions."
        )
    return syn


def tune_epochs_ctgan(
    train_real: pd.DataFrame,
    dev_real: pd.DataFrame,
    target: str,
    metadata,
    base_params: Dict[str, Any],
    epochs_grid: Tuple[int, ...],
    metric: str,
    syn_n: int,
    case_frac: float,
    batch_size: Optional[int],
    max_tries_per_batch: int,
    seed: int,
) -> Tuple[int, pd.DataFrame]:
    rows = []
    best_ep = None
    best_score = None

    for ep in epochs_grid:
        params = dict(base_params)
        params["epochs"] = int(ep)
        # params.setdefault("random_state", seed)

        from sdv.single_table import CTGANSynthesizer
        synther = CTGANSynthesizer(metadata, **params)
        synther.fit(train_real)

        syn_df = conditional_sample(
            synther, target=target, total_n=syn_n, case_frac=case_frac,
            batch_size=batch_size, max_tries_per_batch=max_tries_per_batch
        )

        scores = proxy_score(syn_df, dev_real, target)
        score = scores[metric]
        rows.append({"epochs": ep, **scores})

        if best_score is None or score > best_score:
            best_score = score
            best_ep = ep

    out = pd.DataFrame(rows).sort_values(by=metric, ascending=False).reset_index(drop=True)
    assert best_ep is not None
    return int(best_ep), out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_csv", required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--out_dir", required=True)

    ap.add_argument("--test_size", type=float, default=0.10)
    ap.add_argument("--dev_within_trainval", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--synth", default="CTGAN", help="CTGAN or GaussianCopula")
    ap.add_argument("--synth_params", default=None, help="JSON string or path to json file")

    ap.add_argument("--tune_epochs", action="store_true")
    ap.add_argument("--epochs_grid", default="50,100,200,300")
    ap.add_argument("--metric", default="pr_auc", help="pr_auc or roc_auc")
    ap.add_argument("--tune_syn_n", type=int, default=0)

    ap.add_argument("--syn_n", type=int, default=10000)
    ap.add_argument("--case_frac", type=float, default=0.5)
    ap.add_argument("--batch_size", type=int, default=0)
    ap.add_argument("--max_tries_per_batch", type=int, default=200)

    ap.add_argument("--save_splits", action="store_true")

    args = ap.parse_args()
    # ---- reproducibility (best-effort; SDV CTGAN itself doesn't take random_state)
    random.seed(args.seed); np.random.seed(args.seed)
    try:
        import torch
        torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    except Exception:
        pass

    cfg = Config(
        input_csv=args.input_csv,
        target=args.target,
        out_dir=args.out_dir,
        test_size=args.test_size,
        dev_within_trainval=args.dev_within_trainval,
        seed=args.seed,
        synth=args.synth,
        synth_params=args.synth_params,
        tune_epochs=bool(args.tune_epochs),
        epochs_grid=tuple(int(x) for x in args.epochs_grid.split(",") if x.strip()),
        metric=args.metric,
        tune_syn_n=args.tune_syn_n,
        syn_n=args.syn_n,
        case_frac=args.case_frac,
        batch_size=(None if args.batch_size == 0 else int(args.batch_size)),
        max_tries_per_batch=args.max_tries_per_batch,
        save_splits=bool(args.save_splits),
    )

    ensure_dir(cfg.out_dir)
    with open(os.path.join(cfg.out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=2)

    df = pd.read_csv(cfg.input_csv)
    if cfg.target not in df.columns:
        raise ValueError(f"Target column '{cfg.target}' not found.")
    df = coerce_binary(df, cfg.target)

    # split (test locked)
    train_real, dev_real, test_real = split_train_dev_test(
        df, target=cfg.target, test_size=cfg.test_size,
        dev_within_trainval=cfg.dev_within_trainval, seed=cfg.seed
    )
    if cfg.save_splits:
        train_real.to_csv(os.path.join(cfg.out_dir, "real_train.csv"), index=False)
        dev_real.to_csv(os.path.join(cfg.out_dir, "real_dev.csv"), index=False)
        test_real.to_csv(os.path.join(cfg.out_dir, "real_test_LOCKED.csv"), index=False)

    base_params = read_json_maybe_path(cfg.synth_params)
    # base_params.setdefault("random_state", cfg.seed)

    # (optional) tune epochs for CTGAN only
    best_ep = None
    metadata_train = make_metadata(train_real)

    synth_l = cfg.synth.lower()
    if cfg.tune_epochs and synth_l == "ctgan":
        tune_n = cfg.tune_syn_n if cfg.tune_syn_n > 0 else min(cfg.syn_n, len(train_real) * 2)
        best_ep, tuning_df = tune_epochs_ctgan(
            train_real=train_real,
            dev_real=dev_real,
            target=cfg.target,
            metadata=metadata_train,
            base_params=base_params,
            epochs_grid=cfg.epochs_grid,
            metric=cfg.metric,
            syn_n=tune_n,
            case_frac=cfg.case_frac,
            batch_size=cfg.batch_size,
            max_tries_per_batch=cfg.max_tries_per_batch,
            seed=cfg.seed,
        )
        tuning_df.to_csv(os.path.join(cfg.out_dir, "epoch_tuning_ctgan.csv"), index=False)
        with open(os.path.join(cfg.out_dir, "best_epoch.json"), "w", encoding="utf-8") as f:
            json.dump({"best_epochs": best_ep, "metric": cfg.metric}, f, indent=2)

    if cfg.tune_epochs and synth_l != "ctgan":
        print("[INFO] tune_epochs ignored for GaussianCopula (no epochs parameter).")

    # fit final synthesizer on train+dev (still no test)
    # trainval = pd.concat([train_real, dev_real], axis=0, ignore_index=True)
    # metadata = make_metadata(trainval)

    # final_params = dict(base_params)
    # if best_ep is not None:
    #     final_params["epochs"] = int(best_ep)

    # synthesizer = make_synth(cfg.synth, metadata, final_params)
    # synthesizer.fit(trainval)

    # # SDV provides .save() for synthesizers
    # synthesizer.save(os.path.join(cfg.out_dir, f"{cfg.synth.lower()}_synthesizer.pkl"))

    # # generate final synthetic with controlled ratio
    # syn_final = conditional_sample(
    #     synthesizer, target=cfg.target, total_n=cfg.syn_n, case_frac=cfg.case_frac,
    #     batch_size=cfg.batch_size, max_tries_per_batch=cfg.max_tries_per_batch
    # )
    # syn_final.to_csv(os.path.join(cfg.out_dir, "synthetic_final.csv"), index=False)

    summary = {
        "synth": cfg.synth,
        "best_epochs": best_ep,
        "requested_syn_n": cfg.syn_n,
        "requested_case_frac": cfg.case_frac,
        # "observed_case_frac": float(syn_final[cfg.target].mean()),
        "train_rows": int(len(train_real)),
        "dev_rows": int(len(dev_real)),
        "test_rows": int(len(test_real)),
    }
    with open(os.path.join(cfg.out_dir, "run_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("[DONE]")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
