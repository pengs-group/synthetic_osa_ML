#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
fig2_syn_casefrac_nsyn_runner.py

Fixed split (80/20 stratified) => test locked for all tasks
Baseline (no synthetic) per repeat
Grid over: syn_case_frac × n_syn × epochs (epochs can be a single value or a list)
CTGAN trained on REAL TRAIN per task; conditional sampling to control syn_case_frac
Downstream: simple XGBoost; evaluate on locked REAL TEST
Save synthetic dataset always; save synthesizer optionally via --save_model
Parallel: each GPU runs `--tasks_per_gpu` concurrent workers pulling from a per-GPU task queue
Task folders named by sequential id (not GPU id)
All outputs under --out_dir
Print total runtime at end
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import traceback
from dataclasses import dataclass, asdict
from typing import List, Optional, Tuple, Dict, Any

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

# XGBoost
try:
    import xgboost as xgb
except Exception as e:
    raise ImportError(
        "xgboost is required. Install with:\n"
        "  pip install xgboost\n"
        f"Original error: {repr(e)}"
    )


# -----------------------------
# Utilities
# -----------------------------
def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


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


def split_train_test_locked(
    df: pd.DataFrame,
    target: str,
    test_size: float,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    y = df[target].astype(int).values
    idx = np.arange(len(df))
    sss = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    tr_idx, te_idx = next(sss.split(idx, y))
    train = df.iloc[tr_idx].reset_index(drop=True)
    test = df.iloc[te_idx].reset_index(drop=True)
    return train, test


def set_global_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    # Same style as your stable pipeline: dense one-hot + standard scaling for numeric
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]

    num_tf = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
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


def make_xgb_model(
    seed: int,
    use_gpu: bool,
    n_estimators: int,
    max_depth: int,
    learning_rate: float,
    subsample: float,
    colsample_bytree: float,
) -> xgb.XGBClassifier:
    params = dict(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        reg_lambda=1.0,
        min_child_weight=1.0,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=seed,
        n_jobs=1,  # avoid oversubscription in multi-proc
        verbosity=0,
    )
    if use_gpu:
        # modern xgboost: tree_method='hist' + device='cuda'
        params["tree_method"] = "hist"
        params["device"] = "cuda"
    else:
        params["tree_method"] = "hist"
        params["device"] = "cpu"

    return xgb.XGBClassifier(**params)


def eval_model_on_test(model: Pipeline, test_df: pd.DataFrame, target: str) -> Dict[str, float]:
    X_te = test_df.drop(columns=[target])
    y_te = test_df[target].astype(int).values
    p = model.predict_proba(X_te)[:, 1]
    return {
        "pr_auc": float(average_precision_score(y_te, p)) if len(np.unique(y_te)) == 2 else float("nan"),
        "roc_auc": float(roc_auc_score(y_te, p)) if len(np.unique(y_te)) == 2 else float("nan"),
    }


# -----------------------------
# SDV helpers (new API preferred; fallback if needed)
# -----------------------------
def _import_sdv():
    from sdv.single_table import CTGANSynthesizer
    try:
        from sdv.metadata import Metadata
        meta_mode = "new"
        MetaCls = Metadata
    except Exception:
        from sdv.metadata import SingleTableMetadata
        meta_mode = "old"
        MetaCls = SingleTableMetadata
    return CTGANSynthesizer, MetaCls, meta_mode


def make_metadata(train_df: pd.DataFrame):
    _, MetaCls, meta_mode = _import_sdv()
    if meta_mode == "new":
        md = MetaCls.detect_from_dataframe(data=train_df)
    else:
        md = MetaCls()
        md.detect_from_dataframe(train_df)
    return md, meta_mode


def make_ctgan_synth(metadata, epochs: int, seed: int):
    CTGANSynthesizer, _, _ = _import_sdv()
    init_vars = CTGANSynthesizer.__init__.__code__.co_varnames

    params: Dict[str, Any] = dict(epochs=int(epochs), verbose=False)
    if "enable_gpu" in init_vars:
        params["enable_gpu"] = True
    else:
        params["cuda"] = True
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
    from sdv.sampling import Condition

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


# -----------------------------
# Baseline + Task
# -----------------------------
def run_baseline_once(
    train_real: pd.DataFrame,
    test_real: pd.DataFrame,
    target: str,
    seed: int,
    xgb_use_gpu: bool,
    xgb_params: Dict[str, Any],
) -> Dict[str, float]:
    X_tr = train_real.drop(columns=[target])
    y_tr = train_real[target].astype(int).values

    pre = build_preprocessor(X_tr)
    clf = make_xgb_model(seed=seed, use_gpu=xgb_use_gpu, **xgb_params)
    model = Pipeline([("pre", pre), ("clf", clf)])
    model.fit(X_tr, y_tr)
    return eval_model_on_test(model, test_real, target)


@dataclass
class Task:
    task_index: int
    rep: int
    syn_case_frac: float
    n_syn: int
    epochs: int
    seed: int


@dataclass
class TaskResult:
    task_index: int
    rep: int
    syn_case_frac: float
    n_syn: int
    epochs: int
    seed: int
    status: str

    baseline_pr_auc: float
    baseline_roc_auc: float

    pr_auc: float
    roc_auc: float

    train_rows: int
    test_rows: int
    syn_pos: int
    syn_neg: int
    syn_frac_pos: float

    task_dir: str
    synthesizer_path: str
    synthetic_csv: str

    runtime_sec: float
    error: str = ""


def make_tasks(
    syn_case_frac_grid: List[float],
    n_syn_grid: List[int],
    epochs_grid: List[int],
    repeats: int,
    base_seed: int,
) -> List[Task]:
    tasks: List[Task] = []
    idx = 1
    for rep in range(repeats):
        for scf in syn_case_frac_grid:
            for ns in n_syn_grid:
                for ep in epochs_grid:
                    seed = base_seed + rep * 10000 + idx * 100 + ep
                    tasks.append(Task(
                        task_index=idx,
                        rep=rep,
                        syn_case_frac=float(scf),
                        n_syn=int(ns),
                        epochs=int(ep),
                        seed=int(seed),
                    ))
                    idx += 1
    return tasks


def split_tasks_round_robin(tasks: List[Task], ngpu: int) -> List[List[Task]]:
    buckets = [[] for _ in range(ngpu)]
    for i, t in enumerate(tasks):
        buckets[i % ngpu].append(t)
    return buckets


def run_one_task(
    task: Task,
    out_dir: str,
    train_real: pd.DataFrame,
    test_real: pd.DataFrame,
    target: str,
    batch_size: Optional[int],
    max_tries_per_batch: int,
    xgb_use_gpu: bool,
    xgb_params: Dict[str, Any],
    baseline_scores_by_rep: Dict[int, Dict[str, float]],
    save_model: bool,
) -> TaskResult:
    t0 = time.time()

    task_tag = (
        f"task_{task.task_index:04d}"
        f"__rep{task.rep}"
        f"__syncf{task.syn_case_frac:g}"
        f"__nsyn{task.n_syn}"
        f"__ep{task.epochs}"
    )
    task_dir = os.path.join(out_dir, task_tag)
    ensure_dir(task_dir)

    synthesizer_path = os.path.join(task_dir, "ctgan_synthesizer.pkl")
    synthetic_csv = os.path.join(task_dir, f"synthetic__syncf{task.syn_case_frac:g}__nsyn{task.n_syn}.csv")

    try:
        set_global_seeds(task.seed)

        base = baseline_scores_by_rep[task.rep]
        baseline_pr_auc = float(base["pr_auc"])
        baseline_roc_auc = float(base["roc_auc"])

        # 1) Train synthesizer on REAL TRAIN
        md, meta_mode = make_metadata(train_real)
        synther = make_ctgan_synth(md, epochs=task.epochs, seed=task.seed)
        synther.fit(train_real)

        # 2) Save synthesizer if requested
        if save_model:
            if hasattr(synther, "save"):
                synther.save(synthesizer_path)
            else:
                import pickle
                with open(synthesizer_path, "wb") as f:
                    pickle.dump(synther, f)
        else:
            synthesizer_path = ""  # keep empty to indicate not saved

        # 3) Conditional sample synthetic
        syn_df = conditional_sample(
            synther,
            target=target,
            total_n=task.n_syn,
            case_frac=task.syn_case_frac,
            batch_size=batch_size,
            max_tries_per_batch=max_tries_per_batch,
        )

        syn_pos = int(syn_df[target].astype(int).sum())
        syn_neg = int(len(syn_df) - syn_pos)
        syn_frac_pos = float(syn_df[target].astype(int).mean()) if len(syn_df) > 0 else float("nan")

        # 4) Save synthetic dataset (always)
        syn_df.to_csv(synthetic_csv, index=False)

        # 5) Downstream XGBoost on (train + syn) -> eval on locked test
        train_aug = pd.concat([train_real, syn_df], axis=0, ignore_index=True)
        X_tr = train_aug.drop(columns=[target])
        y_tr = train_aug[target].astype(int).values

        pre = build_preprocessor(X_tr)
        clf = make_xgb_model(seed=task.seed, use_gpu=xgb_use_gpu, **xgb_params)
        model = Pipeline([("pre", pre), ("clf", clf)])
        model.fit(X_tr, y_tr)

        scores = eval_model_on_test(model, test_real, target)

        # per-task summary JSON
        per_task_summary = dict(
            task=asdict(task),
            meta_mode=meta_mode,
            baseline=base,
            syn_stats=dict(syn_pos=syn_pos, syn_neg=syn_neg, syn_frac_pos=syn_frac_pos),
            scores=scores,
            train_rows=int(len(train_real)),
            test_rows=int(len(test_real)),
            xgb_params=xgb_params,
            xgb_use_gpu=bool(xgb_use_gpu),
            save_model=bool(save_model),
        )
        with open(os.path.join(task_dir, "task_summary.json"), "w", encoding="utf-8") as f:
            json.dump(per_task_summary, f, indent=2)

        rt = time.time() - t0
        return TaskResult(
            task_index=task.task_index,
            rep=task.rep,
            syn_case_frac=task.syn_case_frac,
            n_syn=task.n_syn,
            epochs=task.epochs,
            seed=task.seed,
            status="ok",
            baseline_pr_auc=baseline_pr_auc,
            baseline_roc_auc=baseline_roc_auc,
            pr_auc=float(scores["pr_auc"]),
            roc_auc=float(scores["roc_auc"]),
            train_rows=int(len(train_real)),
            test_rows=int(len(test_real)),
            syn_pos=syn_pos,
            syn_neg=syn_neg,
            syn_frac_pos=syn_frac_pos,
            task_dir=task_dir,
            synthesizer_path=synthesizer_path,
            synthetic_csv=synthetic_csv,
            runtime_sec=rt,
            error="",
        )

    except Exception:
        rt = time.time() - t0
        err = traceback.format_exc(limit=60)
        with open(os.path.join(task_dir, "ERROR.txt"), "w", encoding="utf-8") as f:
            f.write(err)
        return TaskResult(
            task_index=task.task_index,
            rep=task.rep,
            syn_case_frac=task.syn_case_frac,
            n_syn=task.n_syn,
            epochs=task.epochs,
            seed=task.seed,
            status="error",
            baseline_pr_auc=float("nan"),
            baseline_roc_auc=float("nan"),
            pr_auc=float("nan"),
            roc_auc=float("nan"),
            train_rows=int(len(train_real)),
            test_rows=int(len(test_real)),
            syn_pos=0,
            syn_neg=0,
            syn_frac_pos=float("nan"),
            task_dir=task_dir,
            synthesizer_path=synthesizer_path,
            synthetic_csv=synthetic_csv,
            runtime_sec=rt,
            error=err,
        )


# -----------------------------
# Multi-worker per GPU (queue consumer)
# -----------------------------
def worker_consumer(
    gpu_id: int,
    task_queue,  # multiprocessing.Queue
    out_dir: str,
    train_real: pd.DataFrame,
    test_real: pd.DataFrame,
    target: str,
    batch_size: Optional[int],
    max_tries_per_batch: int,
    xgb_use_gpu: bool,
    xgb_params: Dict[str, Any],
    baseline_scores_by_rep: Dict[int, Dict[str, float]],
    save_model: bool,
    part_csv: str,
):
    # pin SDV/torch to one GPU
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    header_written = False
    while True:
        task = task_queue.get()
        if task is None:
            break

        res = run_one_task(
            task=task,
            out_dir=out_dir,
            train_real=train_real,
            test_real=test_real,
            target=target,
            batch_size=batch_size,
            max_tries_per_batch=max_tries_per_batch,
            xgb_use_gpu=xgb_use_gpu,
            xgb_params=xgb_params,
            baseline_scores_by_rep=baseline_scores_by_rep,
            save_model=save_model,
        )
        pd.DataFrame([asdict(res)]).to_csv(part_csv, mode="a", index=False, header=(not header_written))
        header_written = True


# -----------------------------
# Main
# -----------------------------
def main():
    t0_all = time.time()

    ap = argparse.ArgumentParser()
    ap.add_argument("--input_csv", required=True, help="Input CSV")
    ap.add_argument("--target", required=True, help="Binary label column")
    ap.add_argument("--out_dir", required=True, help="Output folder (all files inside)")
    ap.add_argument("--test_size", type=float, default=0.2, help="Locked test fraction (default 0.2)")
    ap.add_argument("--seed", type=int, default=42, help="Base seed for reproducibility")

    # grids
    ap.add_argument("--syn_case_frac_grid", default="0.003,0.2,0.5")
    ap.add_argument("--n_syn_grid", default="1000,5000,20000,100000")
    ap.add_argument("--epochs", type=str, default="500", help="CTGAN epochs. Accepts single int (e.g., 500) or comma-separated list (e.g., 50,300,500)")
    ap.add_argument("--repeats", type=int, default=3)

    # conditional sampling controls
    ap.add_argument("--batch_size", type=int, default=0, help="0 means SDV default")
    ap.add_argument("--max_tries_per_batch", type=int, default=200)

    # parallelization
    ap.add_argument("--ngpu", type=int, default=4)
    ap.add_argument(
        "--tasks_per_gpu",
        type=int,
        default=1,
        help="Concurrency per GPU (number of parallel workers on each GPU).",
    )

    # save model flag
    ap.add_argument(
        "--save_model",
        action="store_true",
        help="If set, save CTGAN synthesizer for each task. Otherwise only save synthetic CSV.",
    )

    # downstream XGB
    ap.add_argument("--xgb_use_gpu", action="store_true", help="Use GPU for XGBoost too (optional)")
    ap.add_argument("--xgb_n_estimators", type=int, default=400)
    ap.add_argument("--xgb_max_depth", type=int, default=4)
    ap.add_argument("--xgb_learning_rate", type=float, default=0.05)
    ap.add_argument("--xgb_subsample", type=float, default=0.8)
    ap.add_argument("--xgb_colsample_bytree", type=float, default=0.8)

    args = ap.parse_args()

    if args.tasks_per_gpu < 1:
        raise ValueError("--tasks_per_gpu must be >= 1 (it is concurrency per GPU).")

    ensure_dir(args.out_dir)

    # Save top-level config
    with open(os.path.join(args.out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)

    # Load data
    df = pd.read_csv(args.input_csv)
    if args.target not in df.columns:
        raise ValueError(f"Target column '{args.target}' not found.")
    df = coerce_binary(df, args.target)

    # Fixed train/test split (locked)
    train_real, test_real = split_train_test_locked(df, args.target, test_size=args.test_size, seed=args.seed)

    # Save locked splits for reproducibility
    train_real.to_csv(os.path.join(args.out_dir, "real_train_LOCKED.csv"), index=False)
    test_real.to_csv(os.path.join(args.out_dir, "real_test_LOCKED.csv"), index=False)

    # Parse grids
    syn_case_frac_grid = [float(x.strip()) for x in args.syn_case_frac_grid.split(",") if x.strip()]
    n_syn_grid = [int(x.strip()) for x in args.n_syn_grid.split(",") if x.strip()]
    epochs_grid = [int(x.strip()) for x in str(args.epochs).split(",") if x.strip()]
    if any(ep <= 0 for ep in epochs_grid):
        raise ValueError(f"--epochs must be positive int(s). Got: {epochs_grid}")

    # Build tasks
    tasks = make_tasks(
        syn_case_frac_grid=syn_case_frac_grid,
        n_syn_grid=n_syn_grid,
        epochs_grid=epochs_grid,
        repeats=args.repeats,
        base_seed=args.seed,
    )

    # Baseline per repeat (same locked split)
    xgb_params = dict(
        n_estimators=args.xgb_n_estimators,
        max_depth=args.xgb_max_depth,
        learning_rate=args.xgb_learning_rate,
        subsample=args.xgb_subsample,
        colsample_bytree=args.xgb_colsample_bytree,
    )

    baseline_scores_by_rep: Dict[int, Dict[str, float]] = {}
    for rep in range(args.repeats):
        seed_rep = args.seed + rep * 10000 + 999
        set_global_seeds(seed_rep)
        baseline_scores_by_rep[rep] = run_baseline_once(
            train_real=train_real,
            test_real=test_real,
            target=args.target,
            seed=seed_rep,
            xgb_use_gpu=bool(args.xgb_use_gpu),
            xgb_params=xgb_params,
        )

    with open(os.path.join(args.out_dir, "baseline_by_rep.json"), "w", encoding="utf-8") as f:
        json.dump(baseline_scores_by_rep, f, indent=2)

    # Distribute tasks to GPUs (round-robin)
    buckets = split_tasks_round_robin(tasks, ngpu=args.ngpu)

    print(f"[INFO] Locked split: train={len(train_real)} rows, test={len(test_real)} rows")
    print(f"[INFO] Total tasks: {len(tasks)}  (repeats={args.repeats})")
    for g in range(args.ngpu):
        print(f"[INFO] GPU {g}: total queued tasks = {len(buckets[g])}, concurrency = {args.tasks_per_gpu}")

    batch_size = None if args.batch_size == 0 else int(args.batch_size)

    # Multiprocessing: per-GPU queue + tasks_per_gpu consumers
    import multiprocessing as mp
    ctx = mp.get_context("spawn")

    queues = [ctx.Queue() for _ in range(args.ngpu)]
    for g in range(args.ngpu):
        for t in buckets[g]:
            queues[g].put(t)

    procs = []
    part_csvs = []

    # Start consumers
    for g in range(args.ngpu):
        for w in range(args.tasks_per_gpu):
            part_csv = os.path.join(args.out_dir, f"_results_part_g{g}_w{w}.csv")
            if os.path.exists(part_csv):
                os.remove(part_csv)
            part_csvs.append(part_csv)

            p = ctx.Process(
                target=worker_consumer,
                args=(
                    g,
                    queues[g],
                    args.out_dir,
                    train_real,
                    test_real,
                    args.target,
                    batch_size,
                    args.max_tries_per_batch,
                    bool(args.xgb_use_gpu),
                    xgb_params,
                    baseline_scores_by_rep,
                    bool(args.save_model),
                    part_csv,
                ),
            )
            p.start()
            procs.append(p)

    # Send sentinels (one per consumer)
    for g in range(args.ngpu):
        for _ in range(args.tasks_per_gpu):
            queues[g].put(None)

    bad = False
    for p in procs:
        p.join()
        if p.exitcode != 0:
            bad = True
            print(f"[ERROR] worker exit code {p.exitcode}", file=sys.stderr)

    if bad:
        print("[ERROR] Some workers failed. Check _results_part_g*_w*.csv and task_* folders for ERROR.txt", file=sys.stderr)
        sys.exit(2)

    # Merge results
    dfs = []
    for pth in part_csvs:
        if os.path.exists(pth) and os.path.getsize(pth) > 0:
            dfs.append(pd.read_csv(pth))
    merged = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()

    out_csv = os.path.join(args.out_dir, "results_merged.csv")
    merged.to_csv(out_csv, index=False)

    # Total runtime
    rt_all = time.time() - t0_all
    with open(os.path.join(args.out_dir, "runtime_sec.txt"), "w", encoding="utf-8") as f:
        f.write(str(rt_all) + "\n")

    print(f"[DONE] Merged results -> {out_csv}")
    print(f"[DONE] Total runtime: {rt_all:.1f} sec ({rt_all/60:.2f} min)")
    print(f"[DONE] Output folder: {args.out_dir}")


if __name__ == "__main__":
    main()