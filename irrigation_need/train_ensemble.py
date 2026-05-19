"""Tuned LGBM + XGBoost + CatBoost ensemble for Irrigation Need.

Each model trained 5-fold on the SAME StratifiedKFold splits with class-balanced
sample weights so OOF probabilities are aligned and honestly comparable. Then we
blend (simple mean and OOF-weighted mean) and pick whichever has higher OOF
balanced accuracy.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold

DATA_DIR = Path("sample_data")
OUT_DIR = Path(".")

CLASSES = ["Low", "Medium", "High"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
IDX_TO_CLASS = {i: c for c, i in CLASS_TO_IDX.items()}

CAT_COLS = [
    "Soil_Type",
    "Crop_Type",
    "Crop_Growth_Stage",
    "Season",
    "Irrigation_Type",
    "Water_Source",
    "Mulching_Used",
    "Region",
]

N_SPLITS = 5
SEED = 42


def load():
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    y = train["Irrigation_Need"].map(CLASS_TO_IDX).astype(np.int8)
    test_ids = test["id"]
    train = train.drop(columns=["id", "Irrigation_Need"])
    test = test.drop(columns=["id"])
    for c in CAT_COLS:
        train[c] = train[c].astype("category")
        test[c] = pd.Categorical(test[c], categories=train[c].cat.categories)
    return train, test, y, test_ids


# ---------- per-model trainers ----------

def train_lgb(X, y, X_test, sample_weights, splits):
    print("\n=== LightGBM (baseline-style) ===")
    # Reverted to the baseline 127-leaf config — the wider 255-leaf variant
    # underperformed by ~0.001 BA per fold during the prior run.
    params = dict(
        objective="multiclass",
        num_class=len(CLASSES),
        metric="multi_logloss",
        learning_rate=0.05,
        num_leaves=127,
        min_data_in_leaf=200,
        feature_fraction=0.85,
        bagging_fraction=0.85,
        bagging_freq=1,
        lambda_l2=1.0,
        max_depth=-1,
        verbose=-1,
        n_jobs=-1,
        seed=SEED,
    )
    oof = np.zeros((len(y), len(CLASSES)), dtype=np.float32)
    test_pred = np.zeros((len(X_test), len(CLASSES)), dtype=np.float32)
    for fold, (tr, va) in enumerate(splits):
        ds_tr = lgb.Dataset(X.iloc[tr], y.iloc[tr], weight=sample_weights[tr], categorical_feature=CAT_COLS)
        ds_va = lgb.Dataset(X.iloc[va], y.iloc[va], weight=sample_weights[va], categorical_feature=CAT_COLS, reference=ds_tr)
        m = lgb.train(
            params, ds_tr, num_boost_round=5000, valid_sets=[ds_va], valid_names=["val"],
            callbacks=[lgb.early_stopping(200), lgb.log_evaluation(0)],
        )
        oof[va] = m.predict(X.iloc[va], num_iteration=m.best_iteration)
        test_pred += m.predict(X_test, num_iteration=m.best_iteration) / N_SPLITS
        ba = balanced_accuracy_score(y.iloc[va], oof[va].argmax(1))
        print(f"  fold {fold}: best_iter={m.best_iteration}  val_BA={ba:.5f}")
    return oof, test_pred


def train_xgb(X, y, X_test, sample_weights, splits):
    print("\n=== XGBoost (tuned, hist + native categorical) ===")
    # XGBoost 3.x supports pandas categorical natively when enable_categorical=True
    params = dict(
        objective="multi:softprob",
        num_class=len(CLASSES),
        eval_metric="mlogloss",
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
    oof = np.zeros((len(y), len(CLASSES)), dtype=np.float32)
    test_pred = np.zeros((len(X_test), len(CLASSES)), dtype=np.float32)
    dtest = xgb.DMatrix(X_test, enable_categorical=True)
    for fold, (tr, va) in enumerate(splits):
        dtr = xgb.DMatrix(X.iloc[tr], label=y.iloc[tr], weight=sample_weights[tr], enable_categorical=True)
        dva = xgb.DMatrix(X.iloc[va], label=y.iloc[va], weight=sample_weights[va], enable_categorical=True)
        m = xgb.train(
            params, dtr, num_boost_round=3000,
            evals=[(dva, "val")], early_stopping_rounds=150, verbose_eval=0,
        )
        best_it = m.best_iteration + 1
        oof[va] = m.predict(dva, iteration_range=(0, best_it))
        test_pred += m.predict(dtest, iteration_range=(0, best_it)) / N_SPLITS
        ba = balanced_accuracy_score(y.iloc[va], oof[va].argmax(1))
        print(f"  fold {fold}: best_iter={best_it}  val_BA={ba:.5f}")
    return oof, test_pred


def train_cat(X, y, X_test, sample_weights, splits):
    print("\n=== CatBoost (tuned, native categorical) ===")
    oof = np.zeros((len(y), len(CLASSES)), dtype=np.float32)
    test_pred = np.zeros((len(X_test), len(CLASSES)), dtype=np.float32)
    # CatBoost prefers categorical columns as string/int, not pandas Categorical with NaN allowed
    Xc = X.copy()
    Xc[CAT_COLS] = Xc[CAT_COLS].astype(str)
    Xt = X_test.copy()
    Xt[CAT_COLS] = Xt[CAT_COLS].astype(str)
    test_pool = Pool(Xt, cat_features=CAT_COLS)
    for fold, (tr, va) in enumerate(splits):
        tr_pool = Pool(Xc.iloc[tr], y.iloc[tr], weight=sample_weights[tr], cat_features=CAT_COLS)
        va_pool = Pool(Xc.iloc[va], y.iloc[va], weight=sample_weights[va], cat_features=CAT_COLS)
        m = CatBoostClassifier(
            iterations=1000,
            learning_rate=0.1,
            depth=8,
            l2_leaf_reg=5.0,
            loss_function="MultiClass",
            eval_metric="MultiClass",
            random_seed=SEED,
            od_type="Iter",
            od_wait=60,
            verbose=200,
            thread_count=-1,
        )
        m.fit(tr_pool, eval_set=va_pool, use_best_model=True)
        oof[va] = m.predict_proba(va_pool)
        test_pred += m.predict_proba(test_pool) / N_SPLITS
        ba = balanced_accuracy_score(y.iloc[va], oof[va].argmax(1))
        print(f"  fold {fold}: best_iter={m.get_best_iteration()}  val_BA={ba:.5f}")
    return oof, test_pred


def main():
    t0 = time.time()
    X, X_test, y, test_ids = load()
    print(f"train={X.shape}  test={X_test.shape}  classes={np.bincount(y)}")

    class_counts = np.bincount(y, minlength=len(CLASSES))
    class_weights = len(y) / (len(CLASSES) * class_counts)
    sample_weights = class_weights[y.values].astype(np.float32)

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    splits = list(skf.split(X, y))

    oof_lgb, test_lgb = train_lgb(X, y, X_test, sample_weights, splits)
    oof_xgb, test_xgb = train_xgb(X, y, X_test, sample_weights, splits)
    oof_cat, test_cat = train_cat(X, y, X_test, sample_weights, splits)

    np.savez(OUT_DIR / "oof_probs.npz", lgb=oof_lgb, xgb=oof_xgb, cat=oof_cat, y=y.values)
    np.savez(OUT_DIR / "test_probs.npz", lgb=test_lgb, xgb=test_xgb, cat=test_cat)

    def ba(probs):
        return balanced_accuracy_score(y, probs.argmax(1))

    individual = {"lgb": ba(oof_lgb), "xgb": ba(oof_xgb), "cat": ba(oof_cat)}
    print("\n--- individual OOF balanced accuracy ---")
    for k, v in individual.items():
        print(f"  {k}: {v:.5f}")

    # Simple mean blend
    mean_oof = (oof_lgb + oof_xgb + oof_cat) / 3
    mean_test = (test_lgb + test_xgb + test_cat) / 3
    mean_ba = ba(mean_oof)
    print(f"\nmean blend OOF BA: {mean_ba:.5f}")

    # Weighted blend: weights ∝ exp(50 * BA) so the better models dominate, but
    # we also try a quick grid search over (w_lgb, w_xgb, w_cat) on the simplex.
    best_w = None
    best_ba = -1.0
    for w_lgb in np.arange(0, 1.01, 0.1):
        for w_xgb in np.arange(0, 1.01 - w_lgb + 1e-9, 0.1):
            w_cat = 1.0 - w_lgb - w_xgb
            if w_cat < -1e-9:
                continue
            blended = w_lgb * oof_lgb + w_xgb * oof_xgb + w_cat * oof_cat
            cur = ba(blended)
            if cur > best_ba:
                best_ba = cur
                best_w = (w_lgb, w_xgb, w_cat)
    print(f"grid-search best blend: w={best_w}  OOF BA={best_ba:.5f}")

    candidates = {
        "lgb_only": (oof_lgb, test_lgb, individual["lgb"]),
        "xgb_only": (oof_xgb, test_xgb, individual["xgb"]),
        "cat_only": (oof_cat, test_cat, individual["cat"]),
        "mean_blend": (mean_oof, mean_test, mean_ba),
        "grid_blend": (
            best_w[0] * oof_lgb + best_w[1] * oof_xgb + best_w[2] * oof_cat,
            best_w[0] * test_lgb + best_w[1] * test_xgb + best_w[2] * test_cat,
            best_ba,
        ),
    }
    name, (oof_pick, test_pick, score) = max(candidates.items(), key=lambda kv: kv[1][2])
    print(f"\nPicked: {name}  OOF BA={score:.5f}")
    print("OOF confusion (rows=true Low/Medium/High):")
    print(confusion_matrix(y, oof_pick.argmax(1)))

    test_labels = [IDX_TO_CLASS[i] for i in test_pick.argmax(1)]
    sub = pd.DataFrame({"id": test_ids, "Irrigation_Need": test_labels})
    sub.to_csv(OUT_DIR / "submission_blend.csv", index=False)
    print(f"Wrote submission_blend.csv  dist={sub['Irrigation_Need'].value_counts().to_dict()}")
    print(f"\nTotal time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
