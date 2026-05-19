"""LightGBM baseline for the F1 Pit Stops playground competition.

Target: PitNextLap (binary). Will the driver pit on the next lap?
Metric: AUC (area under ROC curve). Submission is a probability per id.

Strategy
- LightGBM binary with native categorical handling for Driver/Compound/Race/Year.
- 5-fold StratifiedKFold.
- Use early stopping on val AUC.
- Save oof_probs.npy + test_probs.npy for stacking / blending.
- Submission = mean test probability across folds (no thresholding — AUC is
  rank-based).
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

DATA_DIR = Path(".")
OUT_DIR = Path(".")

TARGET = "PitNextLap"
CAT_COLS = ["Driver", "Compound", "Race", "Year"]


def load() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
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


def main() -> None:
    t0 = time.time()
    X, X_test, y, test_ids = load()
    pos_rate = y.mean()
    print(f"train={X.shape}  test={X_test.shape}  pos_rate={pos_rate:.4f}")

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
        seed=42,
    )

    n_splits = 5
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    oof = np.zeros(len(y), dtype=np.float32)
    test_pred = np.zeros(len(X_test), dtype=np.float32)

    for fold, (tr, va) in enumerate(skf.split(X, y)):
        ds_tr = lgb.Dataset(X.iloc[tr], y.iloc[tr], categorical_feature=CAT_COLS)
        ds_va = lgb.Dataset(
            X.iloc[va], y.iloc[va], categorical_feature=CAT_COLS, reference=ds_tr
        )
        model = lgb.train(
            params,
            ds_tr,
            num_boost_round=3000,
            valid_sets=[ds_va],
            valid_names=["val"],
            callbacks=[lgb.early_stopping(100), lgb.log_evaluation(200)],
        )
        oof[va] = model.predict(X.iloc[va], num_iteration=model.best_iteration)
        test_pred += model.predict(X_test, num_iteration=model.best_iteration) / n_splits
        fold_auc = roc_auc_score(y.iloc[va], oof[va])
        print(f"  fold {fold}: best_iter={model.best_iteration}  AUC={fold_auc:.5f}")

    print()
    print(f"OOF AUC:       {roc_auc_score(y, oof):.6f}")
    print(f"OOF log loss:  {log_loss(y, oof):.6f}")

    np.save(OUT_DIR / "oof_probs.npy", oof)
    np.save(OUT_DIR / "test_probs.npy", test_pred)
    print("Saved oof_probs.npy, test_probs.npy")

    sub = pd.DataFrame({"id": test_ids, TARGET: test_pred})
    out_path = OUT_DIR / "submission.csv"
    sub.to_csv(out_path, index=False)
    print(f"Wrote {out_path}  ({len(sub)} rows)")
    print(f"Total time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
