"""Fast lift check: LGBM + engineered features (group context + K-fold TE).

Compares OOF AUC against the LGBM baseline (0.94290). If it lifts, the same
feature path gets folded into the full ensemble.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from features import group_context, add_target_encoding

DATA_DIR = Path(".")
TARGET = "PitNextLap"
CAT_COLS = ["Driver", "Compound", "Race", "Year"]
N_SPLITS = 5
SEED = 42


def main() -> None:
    t0 = time.time()
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    y = train[TARGET].astype(np.int8)
    test_ids = test["id"]
    train = train.drop(columns=["id", TARGET])
    test = test.drop(columns=["id"])

    gc_tr, gc_te = group_context(train, test)
    train = pd.concat([train, gc_tr], axis=1)
    test = pd.concat([test, gc_te], axis=1)
    print(f"train={train.shape}  test={test.shape}  (+{gc_tr.shape[1]} group-context cols)")

    for c in CAT_COLS:
        train[c] = train[c].astype("category")
        test[c] = pd.Categorical(test[c], categories=train[c].cat.categories)

    params = dict(
        objective="binary", metric="auc", learning_rate=0.05, num_leaves=127,
        min_data_in_leaf=200, feature_fraction=0.85, bagging_fraction=0.85,
        bagging_freq=1, lambda_l2=1.0, verbose=-1, n_jobs=-1, seed=SEED,
    )

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    oof = np.zeros(len(y), dtype=np.float32)
    test_pred = np.zeros(len(test), dtype=np.float32)

    for fold, (tr, va) in enumerate(skf.split(train, y)):
        X_tr, X_va = train.iloc[tr], train.iloc[va]
        y_tr = y.iloc[tr]
        X_tr, X_va, X_te = add_target_encoding(X_tr, y_tr, X_va, test)
        feat = [c for c in X_tr.columns]
        ds_tr = lgb.Dataset(X_tr, y_tr, categorical_feature=CAT_COLS)
        ds_va = lgb.Dataset(X_va, y.iloc[va], categorical_feature=CAT_COLS, reference=ds_tr)
        m = lgb.train(
            params, ds_tr, num_boost_round=5000, valid_sets=[ds_va],
            valid_names=["val"], callbacks=[lgb.early_stopping(150), lgb.log_evaluation(0)],
        )
        oof[va] = m.predict(X_va[feat], num_iteration=m.best_iteration)
        test_pred += m.predict(X_te[feat], num_iteration=m.best_iteration) / N_SPLITS
        print(f"  fold {fold}: best_iter={m.best_iteration}  val_AUC={roc_auc_score(y.iloc[va], oof[va]):.6f}")

    auc = roc_auc_score(y, oof)
    print(f"\nOOF AUC (FE): {auc:.6f}   baseline LGBM was 0.942895")
    np.save("oof_fe_lgb.npy", oof)
    np.save("test_fe_lgb.npy", test_pred)

    if fold and (m.feature_importance(importance_type="gain") is not None):
        imp = pd.Series(m.feature_importance("gain"), index=feat).sort_values(ascending=False)
        print("\ntop 15 features by gain (last fold):")
        print(imp.head(15).to_string())
    print(f"\nTotal time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
