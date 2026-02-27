#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Fig2 grid runner (n_real × case_frac × syn_n) based on your proven pipeline logic:
- Use StratifiedShuffleSplit
- Use dense OneHot (sparse_output=False) + StandardScaler + LogisticRegression(lbfgs)
- Use SDV conditional sampling (Condition + sample_from_conditions) to control case_frac in synthetic
- NO saving synthesizer, NO saving synthetic datasets
- Distribute tasks evenly across 4 GPUs (one process per GPU)
- Write one CSV per GPU then merge (avoids concurrent write corruption)

Example:
python fig2_grid_runner_v2.py \
  --input_csv data.csv \
  --target osabaseline \
  --out_csv results_fig2_grid.csv \
  --n_real_grid 20000,100000,502310 \
  --case_frac_grid 0.0015,0.003,0.006 \
  --syn_ratio_grid 0,0.5,1,2 \
  --epochs 200 --metric pr_auc --ngpu 4 --repeats 1
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import math
import random
import traceback
import warnings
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
from sklearn.exceptions import ConvergenceWarning

# --- keep console clean (optional) ---
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings(
    "ignore",
    message=r".*'n_jobs' has no effect since 1\.8.*",
    category=FutureWarning,
)

# ----------------------------
# SDV helpers (new API preferred, fallback to old)
# ----------------------------
def make_metadata(df: pd.DataFrame):
    """
    Prefer new SDV Metadata (removes SingleTableMetadata deprecation warning).
    Fallback to SingleTableMetadata for older SDV.
    """
    try:
        from sdv.metadata import Metadata
        return Metadata.detect_from_dataframe(data=df)
    except Exception:
        from sdv.metadata import SingleTableMetadata
        md = SingleTableMetadata()
        md.detect_from_dataframe(df)
        return md


def make_ctgan(metadata, epochs: int, seed: int):
    """
    Prefer enable_gpu (removes cuda deprecation warning).
    Fallback to cuda for older SDV/ctgan.
    """
    from sdv.single_table import CTGANSynthesizer

    # CTGAN itself historically didn't guarantee random_state; we do best-effort
    params: Dict[str, Any] = dict(epochs=int(epochs), verbose=False)
    init_vars = CTGANSynthesizer.__init__.__code__.co_varnames
    if "enable_gpu" in init_vars:
        params["enable_gpu"] = True
    else:
        params["cuda"] = True

    # some versions accept 'random_state'
    if "random_state" in init_vars:
        params["random_state"] = int(seed)

    return CTGANSynthesizer(metadata, **params)


def conditional_sample(
    synthesizer,
    target: str,
    total_n: int,
    case_frac: float,
    batch_size: Optional[int],
    max_tries_per_batch: int,
) -> pd.DataFrame:
    """Same as your pipeline: SDV conditional sampling."""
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

    kwargs = dict(conditions=conditions, max_tries_per_batch=max_tries_per_batch)
    if batch_size is not None:
        kwargs["batch_size"] = int(batch_size)

    syn = synthesizer.sample_from_conditions(**kwargs)
    if len(syn) != total_n:
        raise RuntimeError(
            f"Returned {len(syn)} rows, expected {total_n}. "
            f"Increase max_tries_per_batch / batch_size, or relax rare conditions."
        )
    return syn


# ----------------------------
# Preprocess + proxy_score (copy your proven logic)
# ----------------------------
def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]

    num_tf = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median")),
               ("scaler", StandardScaler())]
    )
    cat_tf = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="most_frequent")),
               ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]
    )

    return ColumnTransformer(
        transformers=[("num", num_tf, num_cols), ("cat", cat_tf, cat_cols)],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def proxy_score(train_df: pd.DataFrame, test_df: pd.DataFrame, target: str) -> Dict[str, float]:
    X_tr = train_df.drop(columns=[target])
    y_tr = train_df[target].astype(int).values
    X_te = test_df.drop(columns=[target])
    y_te = test_df[target].astype(int).values

    pre = build_preprocessor(X_tr)
    clf = LogisticRegression(max_iter=5000, class_weight="balanced", solver="lbfgs")
    model = Pipeline([("pre", pre), ("clf", clf)])
    model.fit(X_tr, y_tr)

    p = model.predict_proba(X_te)[:, 1]
    out = {
        "pr_auc": float(average_precision_score(y_te, p)) if len(np.unique(y_te)) == 2 else float("nan"),
        "roc_auc": float(roc_auc_score(y_te, p)) if len(np.unique(y_te)) == 2 else float("nan"),
    }
    return out


# ----------------------------
# Sampling / imbalance control for REAL data (n_real + case_frac)
# ----------------------------
def stratified_subsample_n_real(df: pd.DataFrame, target: str, n_real: int, seed: int) -> pd.DataFrame:
    """Subsample n_real rows from full df with stratification."""
    if n_real >= len(df):
        return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    y = df[target].astype(int).values
    idx = np.arange(len(df))
    frac = n_real / len(df)

    # Use StratifiedShuffleSplit for exact-size stratified subsample
    sss = StratifiedShuffleSplit(n_splits=1, test_size=(1.0 - frac), random_state=seed)
    keep_idx, _ = next(sss.split(idx, y))
    sub = df.iloc[keep_idx].sample(frac=1.0, random_state=seed).reset_index(drop=True)
    # If rounding makes it slightly off, trim
    if len(sub) > n_real:
        sub = sub.iloc[:n_real].reset_index(drop=True)
    return sub


def split_train_test_locked(df: pd.DataFrame, target: str, test_size: float, seed: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split into train/test using StratifiedShuffleSplit (same as pipeline)."""
    y = df[target].astype(int).values
    idx = np.arange(len(df))
    sss = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    tr_idx, te_idx = next(sss.split(idx, y))
    train = df.iloc[tr_idx].reset_index(drop=True)
    test = df.iloc[te_idx].reset_index(drop=True)
    return train, test


def downsample_train_to_case_frac(train_df: pd.DataFrame, target: str, case_frac: float, seed: int) -> pd.DataFrame:
    """
    Achieve desired case_frac in REAL train by downsampling the majority class only.
    No oversampling.
    """
    df = train_df.copy()
    y = df[target].astype(int)
    n1 = int((y == 1).sum())
    n0 = int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return df

    current = n1 / (n1 + n0)
    rng = np.random.default_rng(seed)

    if math.isclose(current, case_frac, rel_tol=1e-6):
        return df

    if case_frac < current:
        # too many cases -> downsample cases
        # want n1'/(n1'+n0)=case_frac => n1' = case_frac/(1-case_frac)*n0
        n1_keep = int(math.floor(case_frac / max(1e-12, (1 - case_frac)) * n0))
        n1_keep = max(1, min(n1, n1_keep))
        keep1 = df.index[y == 1].to_numpy()
        keep0 = df.index[y == 0].to_numpy()
        keep1 = rng.choice(keep1, size=n1_keep, replace=False)
        keep = np.concatenate([keep0, keep1])
    else:
        # too few cases -> downsample controls
        # want n1/(n1+n0')=case_frac => n0' = n1*(1-case_frac)/case_frac
        n0_keep = int(math.floor(n1 * (1 - case_frac) / max(1e-12, case_frac)))
        n0_keep = max(1, min(n0, n0_keep))
        keep0 = df.index[y == 0].to_numpy()
        keep1 = df.index[y == 1].to_numpy()
        keep0 = rng.choice(keep0, size=n0_keep, replace=False)
        keep = np.concatenate([keep0, keep1])

    out = df.loc[keep].sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return out


# ----------------------------
# Task / Runner
# ----------------------------
@dataclass
class Task:
    task_id: str
    n_real: int
    case_frac: float
    syn_n: int
    seed: int


@dataclass
class Result:
    task_id: str
    n_real: int
    case_frac_target: float
    syn_n: int
    seed: int
    gpu: int
    status: str
    # realized real train stats
    n_train_real: int
    n_pos_train_real: int
    frac_pos_train_real: float
    # realized synthetic stats
    syn_pos: int
    syn_neg: int
    frac_pos_syn: float
    # final train stats
    n_train_final: int
    frac_pos_train_final: float
    # metrics on real test
    pr_auc: float
    roc_auc: float
    runtime_sec: float
    error: str = ""


def make_tasks(n_real_grid, case_frac_grid, syn_ratio_grid, base_seed, repeats) -> List[Task]:
    tasks = []
    tid = 0
    for n_real in n_real_grid:
        for cf in case_frac_grid:
            for ratio in syn_ratio_grid:
                syn_n = int(round(ratio * n_real))
                for rep in range(repeats):
                    seed = base_seed + tid * 1000 + rep * 17
                    task_id = f"nreal{n_real}__case{cf:g}__syn{syn_n}__rep{rep}"
                    tasks.append(Task(task_id, n_real, cf, syn_n, seed))
                tid += 1
    return tasks


def split_round_robin(tasks: List[Task], ngpu: int) -> List[List[Task]]:
    buckets = [[] for _ in range(ngpu)]
    for i, t in enumerate(tasks):
        buckets[i % ngpu].append(t)
    return buckets


def run_one(task: Task, df_full: pd.DataFrame, target: str,
            test_size: float, epochs: int,
            batch_size: Optional[int], max_tries_per_batch: int,
            metric: str, gpu: int) -> Result:
    t0 = time.time()
    try:
        # reproducibility best-effort
        random.seed(task.seed); np.random.seed(task.seed)
        try:
            import torch
            torch.manual_seed(task.seed); torch.cuda.manual_seed_all(task.seed)
        except Exception:
            pass

        # 1) subsample n_real
        df_sub = stratified_subsample_n_real(df_full, target, task.n_real, seed=task.seed)

        # 2) split train/test (test locked within this task)
        train_raw, test_real = split_train_test_locked(df_sub, target, test_size=test_size, seed=task.seed)

        # 3) enforce imbalance on REAL TRAIN via downsampling
        train_real = downsample_train_to_case_frac(train_raw, target, case_frac=task.case_frac, seed=task.seed + 13)

        n_train_real = len(train_real)
        n_pos_train_real = int(train_real[target].astype(int).sum())
        frac_pos_train_real = float(train_real[target].astype(int).mean()) if n_train_real > 0 else float("nan")

        # 4) synthetic (conditional sampling)
        syn_pos = syn_neg = 0
        frac_pos_syn = float("nan")

        if task.syn_n > 0:
            md = make_metadata(train_real)
            synther = make_ctgan(md, epochs=epochs, seed=task.seed)
            synther.fit(train_real)

            syn_df = conditional_sample(
                synther, target=target, total_n=task.syn_n, case_frac=task.case_frac,
                batch_size=batch_size, max_tries_per_batch=max_tries_per_batch
            )

            syn_pos = int(syn_df[target].astype(int).sum())
            syn_neg = int(len(syn_df) - syn_pos)
            frac_pos_syn = float(syn_df[target].astype(int).mean())

            train_final = pd.concat([train_real, syn_df], axis=0, ignore_index=True)
        else:
            train_final = train_real

        n_train_final = len(train_final)
        frac_pos_train_final = float(train_final[target].astype(int).mean()) if n_train_final > 0 else float("nan")

        # 5) evaluate on REAL TEST using your proxy_score
        scores = proxy_score(train_final, test_real, target)
        pr_auc = scores["pr_auc"]
        roc_auc = scores["roc_auc"]

        rt = time.time() - t0
        return Result(
            task_id=task.task_id,
            n_real=task.n_real,
            case_frac_target=task.case_frac,
            syn_n=task.syn_n,
            seed=task.seed,
            gpu=gpu,
            status="ok",
            n_train_real=n_train_real,
            n_pos_train_real=n_pos_train_real,
            frac_pos_train_real=frac_pos_train_real,
            syn_pos=syn_pos,
            syn_neg=syn_neg,
            frac_pos_syn=frac_pos_syn,
            n_train_final=n_train_final,
            frac_pos_train_final=frac_pos_train_final,
            pr_auc=float(pr_auc),
            roc_auc=float(roc_auc),
            runtime_sec=rt,
            error="",
        )

    except Exception:
        rt = time.time() - t0
        return Result(
            task_id=task.task_id,
            n_real=task.n_real,
            case_frac_target=task.case_frac,
            syn_n=task.syn_n,
            seed=task.seed,
            gpu=gpu,
            status="error",
            n_train_real=0,
            n_pos_train_real=0,
            frac_pos_train_real=float("nan"),
            syn_pos=0,
            syn_neg=0,
            frac_pos_syn=float("nan"),
            n_train_final=0,
            frac_pos_train_final=float("nan"),
            pr_auc=float("nan"),
            roc_auc=float("nan"),
            runtime_sec=rt,
            error=traceback.format_exc(limit=30),
        )


def worker(gpu: int, tasks: List[Task], df_full: pd.DataFrame, target: str,
           out_csv_gpu: str, test_size: float, epochs: int,
           batch_size: Optional[int], max_tries_per_batch: int,
           metric: str):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    header_written = False
    for t in tasks:
        res = run_one(t, df_full, target, test_size, epochs, batch_size, max_tries_per_batch, metric, gpu)
        pd.DataFrame([asdict(res)]).to_csv(out_csv_gpu, mode="a", index=False, header=(not header_written))
        header_written = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_csv", required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--out_csv", required=True)

    ap.add_argument("--n_real_grid", default="20000,100000,502310")
    ap.add_argument("--case_frac_grid", default="0.0015,0.003,0.006")
    ap.add_argument("--syn_ratio_grid", default="0,0.5,1,2")

    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--metric", default="pr_auc", choices=["pr_auc", "roc_auc"])
    ap.add_argument("--test_size", type=float, default=0.2)

    ap.add_argument("--batch_size", type=int, default=0)
    ap.add_argument("--max_tries_per_batch", type=int, default=200)

    ap.add_argument("--ngpu", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--repeats", type=int, default=1)

    args = ap.parse_args()

    n_real_grid = [int(x) for x in args.n_real_grid.split(",") if x.strip()]
    case_frac_grid = [float(x) for x in args.case_frac_grid.split(",") if x.strip()]
    syn_ratio_grid = [float(x) for x in args.syn_ratio_grid.split(",") if x.strip()]
    batch_size = None if args.batch_size == 0 else int(args.batch_size)

    df_full = pd.read_csv(args.input_csv)
    if args.target not in df_full.columns:
        raise ValueError(f"Target column '{args.target}' not found.")

    # coerce to {0,1}
    y = df_full[args.target]
    if y.dtype == bool:
        df_full[args.target] = y.astype(int)
    else:
        uniq = sorted(pd.unique(y.dropna()))
        if set(uniq) == {0, 1}:
            df_full[args.target] = y.astype(int)
        elif len(uniq) == 2:
            mapping = {uniq[0]: 0, uniq[1]: 1}
            df_full[args.target] = y.map(mapping).astype(int)
        else:
            raise ValueError(f"Target must be binary. Got unique values: {uniq}")

    tasks = make_tasks(n_real_grid, case_frac_grid, syn_ratio_grid, args.seed, args.repeats)
    buckets = split_round_robin(tasks, args.ngpu)

    print(f"[INFO] total tasks = {len(tasks)}")
    for g in range(args.ngpu):
        print(f"[INFO] gpu{g} tasks = {len(buckets[g])}")

    import multiprocessing as mp
    ctx = mp.get_context("spawn")

    out_parts = []
    procs = []
    for g in range(args.ngpu):
        out_g = f"{args.out_csv}.gpu{g}.csv"
        out_parts.append(out_g)
        if os.path.exists(out_g):
            os.remove(out_g)
        p = ctx.Process(
            target=worker,
            args=(g, buckets[g], df_full, args.target, out_g,
                  args.test_size, args.epochs, batch_size, args.max_tries_per_batch, args.metric),
        )
        p.start()
        procs.append(p)

    bad = False
    for p in procs:
        p.join()
        if p.exitcode != 0:
            bad = True
            print(f"[ERROR] worker exit code {p.exitcode}", file=sys.stderr)

    if bad:
        print("[ERROR] Some workers failed. Check *.gpuX.csv for tracebacks.", file=sys.stderr)
        sys.exit(2)

    # merge
    dfs = [pd.read_csv(p) for p in out_parts if os.path.exists(p)]
    merged = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
    merged.to_csv(args.out_csv, index=False)
    print(f"[DONE] merged -> {args.out_csv}")
    print("[DONE] per-GPU parts:")
    for p in out_parts:
        print("  ", p)


if __name__ == "__main__":
    main()