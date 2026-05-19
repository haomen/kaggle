"""LightGBM pipeline for the Irrigation Need playground competition.

Target: Low / Medium / High (heavy imbalance — High ~3.3%)
Metric: balanced accuracy (mean of per-class recall)

Strategy
- Treat object columns as native LightGBM categoricals.
- Train multiclass with sample weights = inverse class frequency so the model
  is pushed toward equal per-class recall (which is what balanced accuracy rewards).
- 5-fold StratifiedKFold for honest CV.
- Average out-of-fold probs across folds; final predictions are argmax of the
  class-prior-corrected probabilities (calibration so argmax aligns with
  balanced-accuracy optimum).
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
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


def load() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    y = train["Irrigation_Need"].map(CLASS_TO_IDX).astype(np.int8)
    test_ids = test["id"]
    train = train.drop(columns=["id", "Irrigation_Need"])
    test = test.drop(columns=["id"])
    for c in CAT_COLS:
        train[c] = train[c].astype("category")
        # use the same categories as train to keep encoding consistent
        test[c] = pd.Categorical(test[c], categories=train[c].cat.categories)
    return train, test, y, test_ids


def main() -> None:
    t0 = time.time()
    X, X_test, y, test_ids = load()
    print(f"train={X.shape}  test={X_test.shape}  classes={np.bincount(y)}")

    # Inverse-frequency sample weights → push model to balanced recall.
    class_counts = np.bincount(y, minlength=len(CLASSES))
    class_weights = len(y) / (len(CLASSES) * class_counts)
    sample_weights = class_weights[y.values]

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
        verbose=-1,
        n_jobs=-1,
        seed=42,
    )

    n_splits = 5
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    oof = np.zeros((len(y), len(CLASSES)), dtype=np.float32)
    test_pred = np.zeros((len(X_test), len(CLASSES)), dtype=np.float32)

    for fold, (tr, va) in enumerate(skf.split(X, y)):
        ds_tr = lgb.Dataset(
            X.iloc[tr], y.iloc[tr], weight=sample_weights[tr], categorical_feature=CAT_COLS
        )
        ds_va = lgb.Dataset(
            X.iloc[va], y.iloc[va], weight=sample_weights[va], categorical_feature=CAT_COLS,
            reference=ds_tr,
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
        fold_pred = oof[va].argmax(1)
        ba = balanced_accuracy_score(y.iloc[va], fold_pred)
        print(f"fold {fold}: best_iter={model.best_iteration}  val balanced_acc={ba:.5f}")

    full_pred = oof.argmax(1)
    overall_ba = balanced_accuracy_score(y, full_pred)
    print(f"\nOOF balanced accuracy (argmax): {overall_ba:.5f}")
    print("OOF confusion matrix (rows=true Low/Medium/High):")
    print(confusion_matrix(y, full_pred))

    # Also try class-prior calibration: divide by class prior so each class
    # gets equal weight in the argmax — sometimes squeezes a bit more BA.
    prior = class_counts / class_counts.sum()
    calibrated = oof / prior
    cal_pred = calibrated.argmax(1)
    cal_ba = balanced_accuracy_score(y, cal_pred)
    print(f"OOF balanced accuracy (prior-calibrated): {cal_ba:.5f}")

    use_calibrated = cal_ba > overall_ba
    print(f"Using {'prior-calibrated' if use_calibrated else 'plain argmax'} for submission.")

    final_test_probs = test_pred / prior if use_calibrated else test_pred
    test_labels = [IDX_TO_CLASS[i] for i in final_test_probs.argmax(1)]
    sub = pd.DataFrame({"id": test_ids, "Irrigation_Need": test_labels})
    out_path = OUT_DIR / "submission.csv"
    sub.to_csv(out_path, index=False)
    print(f"Wrote {out_path}  ({len(sub)} rows, dist={sub['Irrigation_Need'].value_counts().to_dict()})")
    print(f"Total time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
