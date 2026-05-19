"""LGBM + XGBoost + CatBoost ensemble for F1 Pit Stops (binary, AUC).

Same 5-fold split across all three models so the OOF probabilities are
aligned. Blend by:
- simple mean
- mean of per-model rank-normalized OOF (rank-averaging — often beats
  probability averaging on AUC because it removes scale/calibration drift)
- 0.05-step grid search on the simplex

Pick the candidate with the highest OOF AUC; write submission_blend.csv.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier, Pool
from scipy.stats import rankdata
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

DATA_DIR = Path(".")
OUT_DIR = Path(".")

TARGET = "PitNextLap"
CAT_COLS = ["Driver", "Compound", "Race", "Year"]

N_SPLITS = 5
SEED = 42


def load():
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    y = train[TARGET].astype(np.int8)
    test_ids = test["id"]
    train = train.drop(columns=["id", TARGET])
    test = test.drop(columns=["id"])
    for c in CAT_COLS:
        train[c] = train[c].astype("category")
        test[c] = pd.Categorical(test[c], categories=train[c].cat.categories)
    return train, test, y, test_ids


def train_lgb(X, y, X_test, splits):
    print("\n=== LightGBM ===")
    params = dict(
        objective="binary",
        metric="auc",
        learning_rate=0.05,
        num_leaves=127,
        min_data_in_leaf=200,
        feature_fraction=0.85,
        bagging_fraction=0.85,
        bagging_freq=1,
        lambda_l2=1.0,
        verbose=-1,
        n_jobs=-1,
        seed=SEED,
    )
    oof = np.zeros(len(y), dtype=np.float32)
    test_pred = np.zeros(len(X_test), dtype=np.float32)
    for fold, (tr, va) in enumerate(splits):
        ds_tr = lgb.Dataset(X.iloc[tr], y.iloc[tr], categorical_feature=CAT_COLS)
        ds_va = lgb.Dataset(X.iloc[va], y.iloc[va], categorical_feature=CAT_COLS, reference=ds_tr)
        m = lgb.train(
            params, ds_tr, num_boost_round=5000,
            valid_sets=[ds_va], valid_names=["val"],
            callbacks=[lgb.early_stopping(150), lgb.log_evaluation(0)],
        )
        oof[va] = m.predict(X.iloc[va], num_iteration=m.best_iteration)
        test_pred += m.predict(X_test, num_iteration=m.best_iteration) / N_SPLITS
        print(f"  fold {fold}: best_iter={m.best_iteration}  val_AUC={roc_auc_score(y.iloc[va], oof[va]):.5f}")
    return oof, test_pred


def train_xgb(X, y, X_test, splits):
    print("\n=== XGBoost (hist + native categorical) ===")
    params = dict(
        objective="binary:logistic",
        eval_metric="auc",
        tree_method="hist",
        learning_rate=0.05,
        max_depth=8,
        min_child_weight=10,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        max_cat_to_onehot=8,
        seed=SEED,
        nthread=-1,
        verbosity=0,
    )
    oof = np.zeros(len(y), dtype=np.float32)
    test_pred = np.zeros(len(X_test), dtype=np.float32)
    dtest = xgb.DMatrix(X_test, enable_categorical=True)
    for fold, (tr, va) in enumerate(splits):
        dtr = xgb.DMatrix(X.iloc[tr], label=y.iloc[tr], enable_categorical=True)
        dva = xgb.DMatrix(X.iloc[va], label=y.iloc[va], enable_categorical=True)
        m = xgb.train(
            params, dtr, num_boost_round=3000,
            evals=[(dva, "val")], early_stopping_rounds=150, verbose_eval=0,
        )
        best_it = m.best_iteration + 1
        oof[va] = m.predict(dva, iteration_range=(0, best_it))
        test_pred += m.predict(dtest, iteration_range=(0, best_it)) / N_SPLITS
        print(f"  fold {fold}: best_iter={best_it}  val_AUC={roc_auc_score(y.iloc[va], oof[va]):.5f}")
    return oof, test_pred


def train_cat(X, y, X_test, splits):
    print("\n=== CatBoost (native categorical) ===")
    oof = np.zeros(len(y), dtype=np.float32)
    test_pred = np.zeros(len(X_test), dtype=np.float32)
    Xc = X.copy()
    Xc[CAT_COLS] = Xc[CAT_COLS].astype(str)
    Xt = X_test.copy()
    Xt[CAT_COLS] = Xt[CAT_COLS].astype(str)
    test_pool = Pool(Xt, cat_features=CAT_COLS)
    for fold, (tr, va) in enumerate(splits):
        tr_pool = Pool(Xc.iloc[tr], y.iloc[tr], cat_features=CAT_COLS)
        va_pool = Pool(Xc.iloc[va], y.iloc[va], cat_features=CAT_COLS)
        m = CatBoostClassifier(
            iterations=1500,
            learning_rate=0.1,
            depth=8,
            l2_leaf_reg=5.0,
            loss_function="Logloss",
            eval_metric="AUC",
            random_seed=SEED,
            od_type="Iter",
            od_wait=60,
            verbose=200,
            thread_count=-1,
        )
        m.fit(tr_pool, eval_set=va_pool, use_best_model=True)
        oof[va] = m.predict_proba(va_pool)[:, 1]
        test_pred += m.predict_proba(test_pool)[:, 1] / N_SPLITS
        print(f"  fold {fold}: best_iter={m.get_best_iteration()}  val_AUC={roc_auc_score(y.iloc[va], oof[va]):.5f}")
    return oof, test_pred


def rank01(x):
    return rankdata(x) / len(x)


def main():
    t0 = time.time()
    X, X_test, y, test_ids = load()
    print(f"train={X.shape}  test={X_test.shape}  pos_rate={y.mean():.4f}")

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    splits = list(skf.split(X, y))

    oof_lgb, test_lgb = train_lgb(X, y, X_test, splits)
    oof_xgb, test_xgb = train_xgb(X, y, X_test, splits)
    oof_cat, test_cat = train_cat(X, y, X_test, splits)

    np.savez(OUT_DIR / "oof_probs.npz", lgb=oof_lgb, xgb=oof_xgb, cat=oof_cat, y=y.values)
    np.savez(OUT_DIR / "test_probs.npz", lgb=test_lgb, xgb=test_xgb, cat=test_cat)

    aucs = {
        "lgb": roc_auc_score(y, oof_lgb),
        "xgb": roc_auc_score(y, oof_xgb),
        "cat": roc_auc_score(y, oof_cat),
    }
    print("\n--- individual OOF AUC ---")
    for k, v in aucs.items():
        print(f"  {k}: {v:.6f}")

    # Mean of raw probabilities
    mean_oof = (oof_lgb + oof_xgb + oof_cat) / 3
    mean_test = (test_lgb + test_xgb + test_cat) / 3
    mean_auc = roc_auc_score(y, mean_oof)
    print(f"\nmean blend (probs)  OOF AUC: {mean_auc:.6f}")

    # Rank-averaged blend — often best for AUC across heterogeneous models
    rank_oof = (rank01(oof_lgb) + rank01(oof_xgb) + rank01(oof_cat)) / 3
    rank_test = (rank01(test_lgb) + rank01(test_xgb) + rank01(test_cat)) / 3
    rank_auc = roc_auc_score(y, rank_oof)
    print(f"rank-avg blend      OOF AUC: {rank_auc:.6f}")

    # Grid search on the simplex over rank-space (smoother optimization surface)
    rl, rx, rc = rank01(oof_lgb), rank01(oof_xgb), rank01(oof_cat)
    rlt, rxt, rct = rank01(test_lgb), rank01(test_xgb), rank01(test_cat)
    best_w, best_auc = None, -1.0
    for w_lgb in np.arange(0, 1.01, 0.05):
        for w_xgb in np.arange(0, 1.01 - w_lgb + 1e-9, 0.05):
            w_cat = 1.0 - w_lgb - w_xgb
            if w_cat < -1e-9:
                continue
            blended = w_lgb * rl + w_xgb * rx + w_cat * rc
            cur = roc_auc_score(y, blended)
            if cur > best_auc:
                best_auc = cur
                best_w = (round(w_lgb, 2), round(w_xgb, 2), round(w_cat, 2))
    print(f"grid blend (ranks)  w={best_w}  OOF AUC: {best_auc:.6f}")

    candidates = {
        "lgb_only": (oof_lgb, test_lgb, aucs["lgb"]),
        "xgb_only": (oof_xgb, test_xgb, aucs["xgb"]),
        "cat_only": (oof_cat, test_cat, aucs["cat"]),
        "mean_blend": (mean_oof, mean_test, mean_auc),
        "rank_blend": (rank_oof, rank_test, rank_auc),
        "grid_blend": (
            best_w[0] * rl + best_w[1] * rx + best_w[2] * rc,
            best_w[0] * rlt + best_w[1] * rxt + best_w[2] * rct,
            best_auc,
        ),
    }
    name, (_, test_pick, score) = max(candidates.items(), key=lambda kv: kv[1][2])
    print(f"\nPicked: {name}  OOF AUC={score:.6f}")

    sub = pd.DataFrame({"id": test_ids, TARGET: test_pick})
    sub.to_csv(OUT_DIR / "submission_blend.csv", index=False)
    print(f"Wrote submission_blend.csv  ({len(sub)} rows)")
    print(f"\nTotal time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
