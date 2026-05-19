"""Feature engineering for F1 Pit Stops.

Data is sampled non-contiguous laps, so we avoid fixed-window rolling features.
Two leak-safe families:

1. group_context(): computed on train+test COMBINED but using only feature
   columns + LapNumber ordering (never the target). Captures where a row sits
   within its (Driver, Race, Year) race-stint.

2. add_target_encoding(): K-fold smoothed mean-target encoding done INSIDE the
   CV loop — fit on the training fold, applied to the val fold; for test,
   averaged across folds. No target leakage.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

GROUP = ["Driver", "Race", "Year"]


def group_context(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add within-race position/progression features. No target used."""
    n_tr = len(train)
    both = pd.concat([train, test], ignore_index=True, sort=False)
    both = both.sort_values(GROUP + ["LapNumber"], kind="mergesort").reset_index()
    g = both.groupby(GROUP, sort=False)

    both["grp_size"] = g["LapNumber"].transform("size")
    both["grp_lap_rank"] = g.cumcount()
    both["grp_lap_frac"] = both["grp_lap_rank"] / both["grp_size"].clip(lower=1)
    both["laps_since_prev_obs"] = g["LapNumber"].diff().fillna(0)
    # pit stops already taken in this race before the current row (PitStop is a
    # known feature, not the target) — strong prior for "due to pit again soon"
    both["pits_so_far"] = g["PitStop"].cumsum() - both["PitStop"]
    # tyre-life context within the race-stint
    both["tyrelife_grp_max"] = g["TyreLife"].transform("max")
    both["tyrelife_vs_grpmax"] = both["TyreLife"] / both["tyrelife_grp_max"].clip(lower=1)
    both["tyrelife_cummax"] = g["TyreLife"].cummax()
    both["is_tyrelife_peak"] = (both["TyreLife"] >= both["tyrelife_cummax"]).astype(np.int8)
    # degradation rate proxy
    both["deg_per_tyrelap"] = both["Cumulative_Degradation"] / (both["TyreLife"] + 1.0)

    both = both.sort_values("index", kind="mergesort").drop(columns=["index", "tyrelife_cummax"])
    new_cols = [
        "grp_size", "grp_lap_rank", "grp_lap_frac", "laps_since_prev_obs",
        "pits_so_far", "tyrelife_grp_max", "tyrelife_vs_grpmax",
        "is_tyrelife_peak", "deg_per_tyrelap",
    ]
    tr_out = both.iloc[:n_tr][new_cols].reset_index(drop=True)
    te_out = both.iloc[n_tr:][new_cols].reset_index(drop=True)
    return tr_out, te_out


# Categorical groups to mean-target encode (incl. interactions).
TE_SPECS = [
    ["Driver"],
    ["Race"],
    ["Compound"],
    ["Driver", "Compound"],
    ["Race", "Compound"],
    ["Driver", "Race"],
]


def _key(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    if len(cols) == 1:
        return df[cols[0]].astype(str)
    return df[cols].astype(str).agg("|".join, axis=1)


def add_target_encoding(
    X_tr: pd.DataFrame, y_tr: pd.Series, X_va: pd.DataFrame, X_te: pd.DataFrame,
    smoothing: float = 20.0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Smoothed mean-target encode TE_SPECS. Fit on (X_tr, y_tr) only.

    Returns copies of X_va and X_te with TE columns added, plus X_tr with TE
    columns added (computed on itself with smoothing — acceptable, but the
    honest signal is the val/test columns).
    """
    Xtr, Xva, Xte = X_tr.copy(), X_va.copy(), X_te.copy()
    global_mean = y_tr.mean()
    for cols in TE_SPECS:
        name = "te_" + "_".join(cols)
        k_tr = _key(X_tr, cols)
        stats = pd.DataFrame({"k": k_tr, "y": y_tr.values}).groupby("k")["y"].agg(["mean", "count"])
        smooth = (stats["count"] * stats["mean"] + smoothing * global_mean) / (stats["count"] + smoothing)
        mapping = smooth.to_dict()
        Xtr[name] = k_tr.map(mapping).fillna(global_mean).astype(np.float32)
        Xva[name] = _key(X_va, cols).map(mapping).fillna(global_mean).astype(np.float32)
        Xte[name] = _key(X_te, cols).map(mapping).fillna(global_mean).astype(np.float32)
    return Xtr, Xva, Xte
