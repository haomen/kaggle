"""Kaggle notebook cell — Irrigation Need (LGBM + XGBoost + CatBoost blend).

How to use:
1. New Kaggle notebook → "Add Input" → Competitions → pick "Predicting
   Irrigation Need". Note the folder name that appears under /kaggle/input/.
2. Paste this whole file into a single cell. Set DATA_DIR below to that folder.
3. (Optional) Notebook Settings → Accelerator → GPU T4/P100, then flip
   USE_GPU = True for ~5x faster CatBoost.
4. Run the cell. Submission lands at /kaggle/working/submission.csv.

Reproduces local OOF balanced accuracy ≈ 0.9691 (XGB + CatBoost blend; LGBM
gets weight 0 from the grid search so it could be dropped, but it's kept here
for safety in case the hosted data differs slightly).
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold

# ---- EDIT THESE TWO LINES IF NEEDED ----
DATA_DIR = Path("/kaggle/input/playground-series-s6e4")  # change to your input folder
USE_GPU = False                                          # set True if GPU accelerator is on
# ----------------------------------------

OUT_DIR = Path("/kaggle/working")

CLASSES = ["Low", "Medium", "High"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
IDX_TO_CLASS = {i: c for c, i in CLASS_TO_IDX.items()}
CAT_COLS = [
    "Soil_Type", "Crop_Type", "Crop_Growth_Stage", "Season",
    "Irrigation_Type", "Water_Source", "Mulching_Used", "Region",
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


def train_lgb(X, y, X_test, sw, splits):
    print("\n=== LightGBM ===")
    params = dict(
        objective="multiclass", num_class=len(CLASSES), metric="multi_logloss",
        learning_rate=0.05, num_leaves=127, min_data_in_leaf=200,
        feature_fraction=0.85, bagging_fraction=0.85, bagging_freq=1,
        lambda_l2=1.0, verbose=-1, n_jobs=-1, seed=SEED,
    )
    if USE_GPU:
        params["device_type"] = "gpu"
    oof = np.zeros((len(y), len(CLASSES)), dtype=np.float32)
    test_pred = np.zeros((len(X_test), len(CLASSES)), dtype=np.float32)
    for fold, (tr, va) in enumerate(splits):
        ds_tr = lgb.Dataset(X.iloc[tr], y.iloc[tr], weight=sw[tr], categorical_feature=CAT_COLS)
        ds_va = lgb.Dataset(X.iloc[va], y.iloc[va], weight=sw[va], categorical_feature=CAT_COLS, reference=ds_tr)
        m = lgb.train(params, ds_tr, num_boost_round=3000, valid_sets=[ds_va],
                      valid_names=["val"], callbacks=[lgb.early_stopping(100), lgb.log_evaluation(0)])
        oof[va] = m.predict(X.iloc[va], num_iteration=m.best_iteration)
        test_pred += m.predict(X_test, num_iteration=m.best_iteration) / N_SPLITS
        print(f"  fold {fold}: best_iter={m.best_iteration}  val_BA={balanced_accuracy_score(y.iloc[va], oof[va].argmax(1)):.5f}")
    return oof, test_pred


def train_xgb(X, y, X_test, sw, splits):
    print("\n=== XGBoost ===")
    params = dict(
        objective="multi:softprob", num_class=len(CLASSES), eval_metric="mlogloss",
        tree_method="hist", learning_rate=0.05, max_depth=8, min_child_weight=10,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0,
        max_cat_to_onehot=8, seed=SEED, nthread=-1, verbosity=0,
    )
    if USE_GPU:
        params["device"] = "cuda"
    oof = np.zeros((len(y), len(CLASSES)), dtype=np.float32)
    test_pred = np.zeros((len(X_test), len(CLASSES)), dtype=np.float32)
    dtest = xgb.DMatrix(X_test, enable_categorical=True)
    for fold, (tr, va) in enumerate(splits):
        dtr = xgb.DMatrix(X.iloc[tr], label=y.iloc[tr], weight=sw[tr], enable_categorical=True)
        dva = xgb.DMatrix(X.iloc[va], label=y.iloc[va], weight=sw[va], enable_categorical=True)
        m = xgb.train(params, dtr, num_boost_round=3000, evals=[(dva, "val")],
                      early_stopping_rounds=150, verbose_eval=0)
        best_it = m.best_iteration + 1
        oof[va] = m.predict(dva, iteration_range=(0, best_it))
        test_pred += m.predict(dtest, iteration_range=(0, best_it)) / N_SPLITS
        print(f"  fold {fold}: best_iter={best_it}  val_BA={balanced_accuracy_score(y.iloc[va], oof[va].argmax(1)):.5f}")
    return oof, test_pred


def train_cat(X, y, X_test, sw, splits):
    print("\n=== CatBoost ===")
    Xc = X.copy(); Xc[CAT_COLS] = Xc[CAT_COLS].astype(str)
    Xt = X_test.copy(); Xt[CAT_COLS] = Xt[CAT_COLS].astype(str)
    test_pool = Pool(Xt, cat_features=CAT_COLS)
    oof = np.zeros((len(y), len(CLASSES)), dtype=np.float32)
    test_pred = np.zeros((len(X_test), len(CLASSES)), dtype=np.float32)
    for fold, (tr, va) in enumerate(splits):
        tr_pool = Pool(Xc.iloc[tr], y.iloc[tr], weight=sw[tr], cat_features=CAT_COLS)
        va_pool = Pool(Xc.iloc[va], y.iloc[va], weight=sw[va], cat_features=CAT_COLS)
        m = CatBoostClassifier(
            iterations=1000, learning_rate=0.1, depth=8, l2_leaf_reg=5.0,
            loss_function="MultiClass", eval_metric="MultiClass",
            random_seed=SEED, od_type="Iter", od_wait=60,
            verbose=0, thread_count=-1,
            task_type="GPU" if USE_GPU else "CPU",
        )
        m.fit(tr_pool, eval_set=va_pool, use_best_model=True)
        oof[va] = m.predict_proba(va_pool)
        test_pred += m.predict_proba(test_pool) / N_SPLITS
        print(f"  fold {fold}: best_iter={m.get_best_iteration()}  val_BA={balanced_accuracy_score(y.iloc[va], oof[va].argmax(1)):.5f}")
    return oof, test_pred


def main():
    t0 = time.time()
    X, X_test, y, test_ids = load()
    print(f"train={X.shape}  test={X_test.shape}  classes={np.bincount(y)}")

    cc = np.bincount(y, minlength=len(CLASSES))
    sw = (len(y) / (len(CLASSES) * cc))[y.values].astype(np.float32)

    splits = list(StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED).split(X, y))

    oof_lgb, test_lgb = train_lgb(X, y, X_test, sw, splits)
    oof_xgb, test_xgb = train_xgb(X, y, X_test, sw, splits)
    oof_cat, test_cat = train_cat(X, y, X_test, sw, splits)

    def ba(p):
        return balanced_accuracy_score(y, p.argmax(1))

    print("\n--- individual OOF balanced accuracy ---")
    for name, p in [("lgb", oof_lgb), ("xgb", oof_xgb), ("cat", oof_cat)]:
        print(f"  {name}: {ba(p):.5f}")

    # Grid search over the 3-simplex with 0.1 step
    best_w, best_ba = None, -1.0
    for w_lgb in np.arange(0, 1.01, 0.1):
        for w_xgb in np.arange(0, 1.01 - w_lgb + 1e-9, 0.1):
            w_cat = 1.0 - w_lgb - w_xgb
            if w_cat < -1e-9:
                continue
            cur = ba(w_lgb * oof_lgb + w_xgb * oof_xgb + w_cat * oof_cat)
            if cur > best_ba:
                best_ba, best_w = cur, (w_lgb, w_xgb, w_cat)
    print(f"\nbest blend weights (lgb,xgb,cat)={best_w}  OOF BA={best_ba:.5f}")
    print("OOF confusion (rows=true Low/Medium/High):")
    blended_oof = best_w[0] * oof_lgb + best_w[1] * oof_xgb + best_w[2] * oof_cat
    print(confusion_matrix(y, blended_oof.argmax(1)))

    test_pred = best_w[0] * test_lgb + best_w[1] * test_xgb + best_w[2] * test_cat
    sub = pd.DataFrame({"id": test_ids, "Irrigation_Need": [IDX_TO_CLASS[i] for i in test_pred.argmax(1)]})
    out_path = OUT_DIR / "submission.csv"
    sub.to_csv(out_path, index=False)
    print(f"\nWrote {out_path}  dist={sub['Irrigation_Need'].value_counts().to_dict()}")
    print(f"Total time: {time.time() - t0:.1f}s")


main()
