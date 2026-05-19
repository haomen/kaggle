"""Ensemble v2 for F1 Pit Stops (binary, AUC).

- Reuse LGB + XGB OOF/test from v1 (oof_probs.npz / test_probs.npz). Splits
  are identical: StratifiedKFold(5, shuffle, seed=42) is deterministic given y.
- Add HistGradientBoosting (different algo family → blend diversity).
- Retune CatBoost: 3-config sweep on fold 0, then run the winner 5-fold and
  seed-average over 3 seeds.
- Blend by mean / rank-avg / 4-way simplex grid search in rank space; pick the
  highest OOF AUC; write submission_blend_v2.csv.
"""

from __future__ import annotations

import itertools
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OrdinalEncoder

DATA_DIR = Path(".")
TARGET = "PitNextLap"
CAT_COLS = ["Driver", "Compound", "Race", "Year"]
# HGB native-categorical cap is max_bins (255); Driver has 887 → ordinal-numeric.
HGB_CAT = ["Compound", "Race", "Year"]
N_SPLITS = 5
SEED = 42
CAT_SEEDS = [42, 1, 2025]


def load():
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    y = train[TARGET].astype(np.int8)
    test_ids = test["id"]
    train = train.drop(columns=["id", TARGET])
    test = test.drop(columns=["id"])
    return train, test, y, test_ids


def run_hgb(train, test, y, splits):
    print("\n=== HistGradientBoosting ===")
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    Xtr = train.copy()
    Xte = test.copy()
    Xtr[CAT_COLS] = enc.fit_transform(train[CAT_COLS].astype(str))
    Xte[CAT_COLS] = enc.transform(test[CAT_COLS].astype(str))
    cat_mask = [c in HGB_CAT for c in Xtr.columns]

    oof = np.zeros(len(y), dtype=np.float32)
    test_pred = np.zeros(len(test), dtype=np.float32)
    for fold, (tr, va) in enumerate(splits):
        m = HistGradientBoostingClassifier(
            loss="log_loss", learning_rate=0.05, max_iter=600,
            max_leaf_nodes=63, min_samples_leaf=200, l2_regularization=1.0,
            categorical_features=cat_mask, early_stopping=True,
            validation_fraction=0.1, n_iter_no_change=50, random_state=SEED,
        )
        m.fit(Xtr.iloc[tr], y.iloc[tr])
        oof[va] = m.predict_proba(Xtr.iloc[va])[:, 1]
        test_pred += m.predict_proba(Xte)[:, 1] / N_SPLITS
        print(f"  fold {fold}: n_iter={m.n_iter_}  val_AUC={roc_auc_score(y.iloc[va], oof[va]):.6f}")
    return oof, test_pred


def cat_pools(train, test):
    Xc = train.copy(); Xc[CAT_COLS] = Xc[CAT_COLS].astype(str)
    Xt = test.copy(); Xt[CAT_COLS] = Xt[CAT_COLS].astype(str)
    return Xc, Xt


def cat_model(depth, l2, seed, iters=1500):
    # GPU: AUC eval-metric is not implemented for the overfitting detector, so
    # use Logloss for early stopping. Final model selection is still by AUC
    # measured externally on OOF, so the optimization target is unchanged.
    return CatBoostClassifier(
        iterations=iters, learning_rate=0.1, depth=depth, l2_leaf_reg=l2,
        loss_function="Logloss", eval_metric="Logloss", random_seed=seed,
        od_type="Iter", od_wait=60, verbose=0,
        task_type="GPU", devices="0", allow_writing_files=False,
    )


def tune_cat(Xc, y, splits):
    print("\n=== CatBoost tuning (fold 0, iters=900) ===")
    tr, va = splits[0]
    grid = [(8, 5), (10, 6), (6, 3)]
    best, best_auc = None, -1.0
    for depth, l2 in grid:
        tp = Pool(Xc.iloc[tr], y.iloc[tr], cat_features=CAT_COLS)
        vp = Pool(Xc.iloc[va], y.iloc[va], cat_features=CAT_COLS)
        m = cat_model(depth, l2, SEED, iters=900)
        m.fit(tp, eval_set=vp, use_best_model=True)
        auc = roc_auc_score(y.iloc[va], m.predict_proba(vp)[:, 1])
        print(f"  depth={depth} l2={l2}: best_iter={m.get_best_iteration()}  val_AUC={auc:.6f}")
        if auc > best_auc:
            best_auc, best = auc, (depth, l2)
    print(f"  -> picked depth={best[0]} l2={best[1]}  (val_AUC={best_auc:.6f})")
    return best


def run_cat(Xc, Xt, y, splits, depth, l2):
    print(f"\n=== CatBoost final (depth={depth} l2={l2}, seed-avg {CAT_SEEDS}) ===")
    test_pool = Pool(Xt, cat_features=CAT_COLS)
    oof = np.zeros(len(y), dtype=np.float32)
    test_pred = np.zeros(len(Xt), dtype=np.float32)
    for fold, (tr, va) in enumerate(splits):
        tp = Pool(Xc.iloc[tr], y.iloc[tr], cat_features=CAT_COLS)
        vp = Pool(Xc.iloc[va], y.iloc[va], cat_features=CAT_COLS)
        oof_seeds = np.zeros(len(va), dtype=np.float64)
        for s in CAT_SEEDS:
            m = cat_model(depth, l2, s)
            m.fit(tp, eval_set=vp, use_best_model=True)
            oof_seeds += m.predict_proba(vp)[:, 1] / len(CAT_SEEDS)
            test_pred += m.predict_proba(test_pool)[:, 1] / (len(CAT_SEEDS) * N_SPLITS)
        oof[va] = oof_seeds
        print(f"  fold {fold}: val_AUC={roc_auc_score(y.iloc[va], oof[va]):.6f}")
    return oof, test_pred


def rank01(x):
    return rankdata(x) / len(x)


def main():
    t0 = time.time()
    train, test, y, test_ids = load()
    print(f"train={train.shape}  test={test.shape}  pos_rate={y.mean():.4f}")

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    splits = list(skf.split(train, y))

    v1o = np.load("oof_probs.npz"); v1t = np.load("test_probs.npz")
    assert np.array_equal(v1o["y"], y.values), "v1 npz y mismatch — splits differ"
    oof_lgb, test_lgb = v1o["lgb"], v1t["lgb"]
    oof_xgb, test_xgb = v1o["xgb"], v1t["xgb"]
    print("reused LGB/XGB OOF from v1 npz")

    oof_hgb, test_hgb = run_hgb(train, test, y, splits)

    Xc, Xt = cat_pools(train, test)
    depth, l2 = tune_cat(Xc, y, splits)
    oof_cat, test_cat = run_cat(Xc, Xt, y, splits, depth, l2)

    np.savez("oof_probs_v2.npz", lgb=oof_lgb, xgb=oof_xgb, cat=oof_cat, hgb=oof_hgb, y=y.values)
    np.savez("test_probs_v2.npz", lgb=test_lgb, xgb=test_xgb, cat=test_cat, hgb=test_hgb)

    oofs = {"lgb": oof_lgb, "xgb": oof_xgb, "cat": oof_cat, "hgb": oof_hgb}
    tests = {"lgb": test_lgb, "xgb": test_xgb, "cat": test_cat, "hgb": test_hgb}
    print("\n--- individual OOF AUC ---")
    for k, v in oofs.items():
        print(f"  {k}: {roc_auc_score(y, v):.6f}")

    names = ["lgb", "xgb", "cat", "hgb"]
    ro = {k: rank01(oofs[k]) for k in names}
    rt = {k: rank01(tests[k]) for k in names}

    mean_oof = np.mean([oofs[k] for k in names], axis=0)
    rank_oof = np.mean([ro[k] for k in names], axis=0)
    mean_auc = roc_auc_score(y, mean_oof)
    rank_auc = roc_auc_score(y, rank_oof)
    print(f"\nmean blend (probs)  OOF AUC: {mean_auc:.6f}")
    print(f"rank-avg blend      OOF AUC: {rank_auc:.6f}")

    # 4-way simplex grid search (0.05 step) in rank space
    steps = 20
    best_w, best_auc = None, -1.0
    for a, b, c in itertools.product(range(steps + 1), repeat=3):
        if a + b + c > steps:
            continue
        d = steps - a - b - c
        w = np.array([a, b, c, d]) / steps
        blended = w[0]*ro["lgb"] + w[1]*ro["xgb"] + w[2]*ro["cat"] + w[3]*ro["hgb"]
        cur = roc_auc_score(y, blended)
        if cur > best_auc:
            best_auc, best_w = cur, w
    print(f"grid blend (ranks)  w(lgb,xgb,cat,hgb)={best_w}  OOF AUC: {best_auc:.6f}")

    cands = {
        "cat_only": (roc_auc_score(y, oof_cat), test_cat),
        "mean_blend": (mean_auc, mean_oof if False else np.mean([tests[k] for k in names], axis=0)),
        "rank_blend": (rank_auc, np.mean([rt[k] for k in names], axis=0)),
        "grid_blend": (best_auc, sum(best_w[i]*rt[names[i]] for i in range(4))),
    }
    pick = max(cands.items(), key=lambda kv: kv[1][0])
    print(f"\nPicked: {pick[0]}  OOF AUC={pick[1][0]:.6f}  (v1 blend was 0.949570)")

    sub = pd.DataFrame({"id": test_ids, TARGET: pick[1][1]})
    sub.to_csv("submission_blend_v2.csv", index=False)
    print(f"Wrote submission_blend_v2.csv ({len(sub)} rows)")
    print(f"\nTotal time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
