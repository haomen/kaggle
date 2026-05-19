# Predicting F1 Pit Stops

Kaggle Playground Series S6E5 — [competition page](https://www.kaggle.com/competitions/playground-series-s6e5).

## Problem

- **Task**: binary classification — predict `PitNextLap` (will the driver pit on the next lap?).
- **Metric**: ROC AUC. Submission is a probability per `id` (rank-based, so no thresholding and calibration is irrelevant).
- **Data**: `train.csv` (439,140 rows), `test.csv` (188,165 rows). 15 features + target. Positive rate ≈ 19.9%, no nulls.
- **Deadline**: 2026-05-31.

### Data-structure gotcha

Rows are **sampled non-contiguous laps**, not full race telemetry: 36,538 of 40,869 `(Driver, Race, Year)` groups skip lap numbers, and `PitNextLap` is *not* the next row's `PitStop` (the real "next lap" usually isn't in the data). Consequence: fixed-window rolling/lag features ("last 3 laps") are invalid. The test set has zero cold-start — every driver/race/year also appears in train.

## Results

| Stage | Model | OOF AUC | Public LB |
|---|---|---|---|
| Baseline | LightGBM, 5-fold, native categoricals | 0.94290 | 0.94358 |
| Feature engineering | LGBM + group-context + K-fold target encoding | 0.93909 | *(not submitted — regression)* |
| v1 ensemble | LGB + XGB + CatBoost, rank-blend grid search | 0.94957 | 0.94931 |
| **v2 ensemble** | **+ HistGradientBoosting, retuned/seed-avg CatBoost** | **0.94987** | **0.94935** |

CV is reliable: OOF↔LB gap is consistently ≈ 0.0003. The decisive jump was baseline → ensemble (+0.0057); refinements after that are diminishing returns (the GBM family appears to be near its plateau on this feature set).

## Techniques

**Cross-validation.** 5-fold `StratifiedKFold(shuffle=True, random_state=42)` everywhere. `KFold.split` is deterministic given `y` + seed, so OOF arrays from different scripts are aligned and reusable across runs (v2 reuses v1's LGB/XGB OOF, guarded by an assert on the saved `y`).

**Base models.**
- *LightGBM* — native categorical handling for `Driver` (887 unique), `Compound`, `Race`, `Year`. 127 leaves, early stopping on val AUC.
- *XGBoost* — `hist` tree method with native pandas-categorical support.
- *CatBoost* — native categorical (ordered target stats). Strongest single model. In v2: depth/l2 tuned on fold 0, then seed-averaged over 3 seeds.
- *HistGradientBoosting* (sklearn) — added in v2 for **algorithmic diversity**. Low-cardinality columns passed as native categoricals; `Driver` ordinal-encoded as numeric (sklearn's 255-bin categorical cap rules out treating it categorically).

**Blending.** Per-model OOF probabilities are converted to **rank space** (`rankdata / n`) before blending — for AUC this removes per-model calibration/scale drift and is consistently ≥ probability averaging. Final weights chosen by a simplex grid search (0.05 step) maximizing OOF AUC. The search repeatedly drops LightGBM (weight 0) and favors CatBoost + HGB, confirming HGB contributed real diversity (40% weight in v2).

**What didn't work.** Group-context features (`pits_so_far`, within-race lap rank, tyre-life-vs-group-max) and leak-safe K-fold smoothed target encoding (`Driver`, `Race`, `Compound`, interactions) **hurt** LGBM (0.94290 → 0.93909, best-iteration count rose ~360→~560 — classic overfitting). Native GBM categorical handling already captures the driver/race signal better than smoothed target encoding on this dataset. Kept in the repo (`features.py`, `train_fe.py`) as a documented dead end.

**Hardware.** CatBoost runs on GPU (`task_type="GPU"`, NVIDIA RTX 2000E Ada, 16 GB) — ~3-5× faster than the 32-thread CPU (v2 ran in 17 min vs a ~50 min CPU projection). Caveat: AUC is not implemented for the GPU overfitting detector, so `eval_metric="Logloss"` is used for early stopping while model/blend selection is still done by AUC measured externally on OOF. sklearn HistGradientBoosting is CPU-only.

## Files

| File | Purpose |
|---|---|
| `train_lgb.py` | LightGBM baseline. Writes `submission.csv`, `oof_probs.npy`, `test_probs.npy`. |
| `train_ensemble.py` | v1 3-model ensemble (LGB+XGB+CAT). Writes `submission_blend.csv`, `oof_probs.npz`, `test_probs.npz`. |
| `features.py` | Feature engineering (group-context + K-fold target encoding). **Dead end — kept for reference.** |
| `train_fe.py` | Fast LGBM lift-check using `features.py`. Confirmed the FE regression. |
| `train_ensemble_v2.py` | v2 4-model ensemble (reuses v1 LGB/XGB OOF, adds HGB, GPU CatBoost). **Best submission.** Writes `submission_blend_v2.csv`, `oof_probs_v2.npz`, `test_probs_v2.npz`. |
| `train.csv` / `test.csv` / `sample_submission.csv` | Competition data (Kaggle CLI download). |

`oof_*` / `test_*` arrays are saved so blends can be re-explored without retraining.

## Reproduce

```bash
# data (requires KAGGLE_API_TOKEN; competition must be joined on the website once)
kaggle competitions download -c playground-series-s6e5 && unzip -o playground-series-s6e5.zip

python3 train_lgb.py            # baseline           -> submission.csv
python3 train_ensemble.py       # v1 blend           -> submission_blend.csv
python3 train_ensemble_v2.py    # v2 blend (best)    -> submission_blend_v2.csv  (needs GPU CatBoost)

# submit
kaggle competitions submit -c playground-series-s6e5 \
  -f submission_blend_v2.csv -m "v2 4-model rank-blend"
```

Dependencies: `lightgbm`, `xgboost`, `catboost` (GPU build), `scikit-learn`, `scipy`, `pandas`, `numpy`.
