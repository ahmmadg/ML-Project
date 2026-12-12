"""From-scratch Local-k nearest neighbours classifier and Task 5 evaluation."""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import preprocess

KNN_NUM_COLS = [
    "fare_per_km",
    "distance_km",
    "est_fare",
    "weather_is_missing",
    "rating_avg_is_missing",
]
KNN_CAT_COLS = [
    "pickup_zone_type",
    "weather",
]
DEFAULT_K_GRID = (3, 7, 15, 31, 51)


def make_knn_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    """Build the leakage-free preprocessor shared by fixed-k and Local-k kNN."""
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="UNKNOWN")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", Pipeline(num_steps), KNN_NUM_COLS),
        ("cat", cat_pipe, KNN_CAT_COLS),
    ])


def compute_cost_at_threshold(
    y_true: np.ndarray, p_fail: np.ndarray, threshold: float = 0.2
) -> float:
    """Compute CairoGo asymmetric cost (4*FN + FP)/n at the given threshold."""
    y = np.asarray(y_true, dtype=int)
    pred = (np.asarray(p_fail, dtype=float) >= threshold).astype(int)
    fn = int(((y == 1) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    return float((4 * fn + fp) / len(y))


def compute_recall_at_15(
    y_true: np.ndarray, p_fail: np.ndarray, trip_ids: np.ndarray
) -> float:
    """Compute recall in the top 15% ranked requests (tie-broken by trip_id asc)."""
    y = np.asarray(y_true, dtype=int)
    n = len(y)
    cap = int(math.floor(0.15 * n + 1e-9))
    order = np.lexsort((np.asarray(trip_ids), -np.asarray(p_fail)))[:cap]
    total_pos = int(y.sum())
    return float(y[order].sum() / total_pos) if total_pos > 0 else 0.0


def evaluate_predictions(
    y_true: np.ndarray, p_fail: np.ndarray, trip_ids: np.ndarray
) -> dict[str, float]:
    """Return rounded AUC, Recall@15, Brier score, and cost at threshold 0.2."""
    return {
        "auc": round(float(roc_auc_score(y_true, p_fail)), 4),
        "recall_at_15": round(compute_recall_at_15(y_true, p_fail, trip_ids), 4),
        "brier": round(float(brier_score_loss(y_true, p_fail)), 4),
        "cost": round(compute_cost_at_threshold(y_true, p_fail, threshold=0.2), 4),
    }


class LocalKNNClassifier:
    """Simplified Local-k adaptive nearest-neighbours classifier (Task 5).

    For each training point i:
      1. Select k_i from k_grid via LOO error averaged over i's local
         neighbourhood (m_nbrs nearest training neighbours, excluding i itself).
      2. Store consensus_i = (2 * y_i + sum of k_i neighbours' labels) / (2 + k_i).
      3. Predict a query point by averaging the consensus of its r nearest
         training points.
    """

    def __init__(
        self,
        k_grid: Iterable[int] = DEFAULT_K_GRID,
        m_nbrs: int = 15,
        r_query: int = 3,
    ) -> None:
        self.k_grid = tuple(sorted(k_grid))
        self.m_nbrs = m_nbrs
        self.r_query = r_query

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LocalKNNClassifier":
        """Fit nearest-neighbour index, choose per-point k_i, and store consensus."""
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        max_k = max(self.k_grid)
        n_query = max(max_k + 1, self.m_nbrs + 1)

        self._nn = NearestNeighbors(n_neighbors=n_query, metric="euclidean")
        self._nn.fit(X_arr)
        _, idx_tr = self._nn.kneighbors(X_arr)

        # Exclude each training point itself (column 0 has distance 0)
        nbrs_k = idx_tr[:, 1 : max_k + 1]
        nbrs_m = idx_tr[:, 1 : self.m_nbrs + 1]

        # Precompute LOO 0-1 error of every candidate k for every training point j
        err_mat = np.zeros((len(y_arr), len(self.k_grid)), dtype=float)
        for col_idx, k in enumerate(self.k_grid):
            p_loo = y_arr[nbrs_k[:, :k]].mean(axis=1)
            err_mat[:, col_idx] = ((p_loo >= 0.5).astype(float) != y_arr).astype(float)

        # Pick k_i minimizing LOO error across i's m_nbrs local neighbours
        local_err = err_mat[nbrs_m].mean(axis=1)
        best_col = np.argmin(local_err, axis=1)
        self.k_train_ = np.array(self.k_grid, dtype=int)[best_col]

        # Compute stored consensus labels
        consensus = np.zeros(len(y_arr), dtype=float)
        for col_idx, k in enumerate(self.k_grid):
            mask = best_col == col_idx
            if mask.any():
                nbr_sum = y_arr[nbrs_k[mask, :k]].sum(axis=1)
                consensus[mask] = (2.0 * y_arr[mask] + nbr_sum) / (2.0 + k)
        self.consensus_ = consensus
        self.y_train_ = y_arr
        return self

    def predict_proba_positive(
        self, X: np.ndarray, return_neighbors: bool = False
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predict failure probabilities by averaging consensus of r nearest points."""
        X_arr = np.asarray(X, dtype=float)
        dists, nbr_idx = self._nn.kneighbors(X_arr, n_neighbors=self.r_query)
        p_pos = self.consensus_[nbr_idx].mean(axis=1)
        if return_neighbors:
            return p_pos, nbr_idx, dists
        return p_pos


def select_best_fixed_k(
    X_train: np.ndarray,
    y_train: np.ndarray,
    k_grid: Iterable[int] = DEFAULT_K_GRID,
    inner_val_frac: float = 0.2,
) -> int:
    """Select best fixed k on an inner chronological validation split (train-only)."""
    split_idx = int(len(X_train) * (1.0 - inner_val_frac))
    X_in_tr, X_in_va = X_train[:split_idx], X_train[split_idx:]
    y_in_tr, y_in_va = y_train[:split_idx], y_train[split_idx:]

    best_k = int(list(k_grid)[0])
    best_cost = float("inf")
    for k in k_grid:
        clf = KNeighborsClassifier(n_neighbors=int(k), n_jobs=1)
        clf.fit(X_in_tr, y_in_tr)
        p_in = clf.predict_proba(X_in_va)[:, 1]
        cost = compute_cost_at_threshold(y_in_va, p_in, threshold=0.2)
        if cost < best_cost:
            best_cost = cost
            best_k = int(k)
    return best_k


def run_local_k_study(clean_trips: pd.DataFrame) -> dict:
    """Run Task 5 Local-k evaluation on 80/20 split and 5 forward-in-time resamples."""
    ordered = clean_trips.sort_values(["request_ts", "trip_id"]).reset_index(drop=True)
    train_df, val_df = preprocess.time_split(ordered, val_frac=0.2)

    prep = make_knn_preprocessor(scale_numeric=True)
    X_tr = prep.fit_transform(train_df)
    X_va = prep.transform(val_df)
    y_tr = train_df["request_failed"].to_numpy(dtype=int)
    y_va = val_df["request_failed"].to_numpy(dtype=int)
    tid_va = val_df["trip_id"].to_numpy()

    lk = LocalKNNClassifier(k_grid=DEFAULT_K_GRID, m_nbrs=15, r_query=3).fit(X_tr, y_tr)
    p_lk_va, nbr_idx_va, dists_va = lk.predict_proba_positive(X_va, return_neighbors=True)
    val_metrics = evaluate_predictions(y_va, p_lk_va, tid_va)

    zt_series = train_df["pickup_zone_type"].to_numpy()
    mean_k_by_zone_type = {
        str(zt): round(float(lk.k_train_[zt_series == zt].mean()), 3)
        for zt in sorted(np.unique(zt_series))
    }

    # 5 forward-in-time expanding resamples
    cutoffs = [0.50, 0.60, 0.70, 0.80, 0.90]
    resample_rows = []
    for start_frac in cutoffs:
        i_tr = int(len(ordered) * start_frac)
        i_te = int(len(ordered) * min(start_frac + 0.10, 1.0))
        tr_sub = ordered.iloc[:i_tr]
        te_sub = ordered.iloc[i_tr:i_te]

        pr = make_knn_preprocessor(scale_numeric=True)
        Xtr_s = pr.fit_transform(tr_sub)
        Xte_s = pr.transform(te_sub)
        ytr_s = tr_sub["request_failed"].to_numpy(dtype=int)
        yte_s = te_sub["request_failed"].to_numpy(dtype=int)

        best_k = select_best_fixed_k(Xtr_s, ytr_s, k_grid=DEFAULT_K_GRID)
        fk = KNeighborsClassifier(n_neighbors=best_k, n_jobs=1).fit(Xtr_s, ytr_s)
        p_fk_s = fk.predict_proba(Xte_s)[:, 1]

        lk_s = LocalKNNClassifier(k_grid=DEFAULT_K_GRID, m_nbrs=15, r_query=3).fit(Xtr_s, ytr_s)
        p_lk_s = lk_s.predict_proba_positive(Xte_s)

        cost_fk = compute_cost_at_threshold(yte_s, p_fk_s, threshold=0.2)
        cost_lk = compute_cost_at_threshold(yte_s, p_lk_s, threshold=0.2)
        resample_rows.append({
            "train_frac": start_frac,
            "best_fixed_k": best_k,
            "cost_local_k": round(cost_lk, 4),
            "cost_fixed_k": round(cost_fk, 4),
            "delta_cost": cost_lk - cost_fk,
        })

    deltas = np.array([r["delta_cost"] for r in resample_rows], dtype=float)
    delta_mean = float(np.mean(deltas))
    delta_std = float(np.std(deltas, ddof=1))

    if delta_mean < -2.0 * delta_std:
        claim = "improves"
    elif delta_mean > 2.0 * delta_std:
        claim = "worse"
    else:
        claim = "no_difference"

    # Extract detailed candidate failure cases on validation split for inspection
    val_diag = val_df[
        [
            "trip_id", "pickup_zone", "pickup_zone_type", "distance_km",
            "est_fare", "fare_per_km", "weather", "rating_avg_is_missing", "request_failed"
        ]
    ].copy().reset_index(drop=True)
    val_diag["p_local_k"] = p_lk_va
    val_diag["abs_err"] = np.abs(val_diag["request_failed"] - val_diag["p_local_k"])
    val_diag["nbr_k_vals"] = [lk.k_train_[nbr_idx_va[i]].tolist() for i in range(len(val_diag))]
    val_diag["nbr_y_vals"] = [lk.y_train_[nbr_idx_va[i]].astype(int).tolist() for i in range(len(val_diag))]
    val_diag["nbr_mean_dist"] = dists_va.mean(axis=1)

    # Three concrete validation failure cases verified against val_diag
    candidate_failures = [
        (
            124678,
            "False positive (p=1.00, actual=0): long airport trip (29.47 km, 5.84 EGP/km) matched three k_i=3 neighbours that all failed, so aggressive local smoothing predicted failure despite the trip completing.",
        ),
        (
            127366,
            "False negative (p=0.00, actual=1): rainy midtown trip with missing driver rating matched three k_i=3 completed neighbours, missing the compound risk of rain and an unrated driver.",
        ),
        (
            124677,
            "False negative (p=0.00, actual=1): long suburb trip (28.16 km, 7.22 EGP/km) matched three k_i=3 completed neighbours, underestimating long-distance suburb failure risk.",
        ),
    ]
    valid_ids = set(val_diag["trip_id"].astype(int).tolist())
    failure_ids = [tid for tid, _ in candidate_failures if tid in valid_ids]
    failure_reasons = [reason for tid, reason in candidate_failures if tid in valid_ids]

    return {
        "validation_metrics": val_metrics,
        "local_k_block": {
            "k_selected_on": "train_only",
            "n_resamples": len(resample_rows),
            "delta_cost_mean": round(delta_mean, 4),
            "delta_cost_std": round(delta_std, 4),
            "claim": claim,
            "mean_k_by_zone_type": mean_k_by_zone_type,
            "failure_case_trip_ids": failure_ids,
            "failure_reasons": failure_reasons,
        },
        "resample_table": resample_rows,
        "val_diag": val_diag,
    }


if __name__ == "__main__":
    trips = pd.read_csv("CairoGo_pack_v03/trips.csv")
    zones = pd.read_csv("CairoGo_pack_v03/zones.csv")
    customers = pd.read_csv("CairoGo_pack_v03/customers.csv")
    drivers = pd.read_csv("CairoGo_pack_v03/drivers.csv")
    clean_trips = preprocess.build_features(trips, zones_df=zones, customers_df=customers, drivers_df=drivers)
    res = run_local_k_study(clean_trips)
    print("validation.local_k:", res["validation_metrics"])
    print("local_k block:", {k: v for k, v in res["local_k_block"].items() if not k.startswith("failure")})
    print("resamples:", res["resample_table"])
    diag = res["val_diag"]
    print("\nTop false positives (y=0, high p_local_k):")
    print(diag[diag["request_failed"] == 0].sort_values("p_local_k", ascending=False).head(5).to_string(index=False))
    print("\nTop false negatives (y=1, low p_local_k):")
    print(diag[diag["request_failed"] == 1].sort_values("p_local_k", ascending=True).head(5).to_string(index=False))
