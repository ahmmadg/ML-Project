"""Model comparison (Task 3) and final holdout ranking/model export (Task 3b)."""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

import local_k
import preprocess

ALL_NUM_COLS = [
    "distance_km",
    "surge_multiplier",
    "est_fare",
    "eta_estimate_min",
    "weather_is_missing",
    "request_hour",
    "request_dayofweek",
    "is_weekend",
    "is_night",
    "fare_per_km",
    "same_zone",
    "pickup_has_metro",
    "dropoff_has_metro",
    "is_customer_home_pickup",
    "experience_months",
    "rating_avg",
    "rating_avg_is_missing",
    "is_driver_home_pickup",
]

ALL_CAT_COLS = [
    "pickup_zone",
    "dropoff_zone",
    "weather",
    "payment_method",
    "service_level",
    "pickup_zone_type",
    "dropoff_zone_type",
    "channel",
    "loyalty_tier",
    "vehicle_type",
]

NN_NUM_COLS = [
    "fare_per_km",
    "distance_km",
    "est_fare",
    "eta_estimate_min",
    "surge_multiplier",
    "rating_avg",
    "weather_is_missing",
    "rating_avg_is_missing",
]

NN_CAT_COLS = [
    "pickup_zone_type",
    "weather",
    "loyalty_tier",
]


def _make_ohe_preprocessor(
    num_cols: list[str], cat_cols: list[str], scale_numeric: bool
) -> ColumnTransformer:
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="UNKNOWN")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", Pipeline(num_steps), num_cols),
        ("cat", cat_pipe, cat_cols),
    ])


def make_hgb_pipeline() -> Pipeline:
    """Build the HistGradientBoostingClassifier pipeline with native categoricals."""
    ord_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="UNKNOWN")),
        (
            "ord",
            OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1,
                encoded_missing_value=-1,
            ),
        ),
    ])
    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), ALL_NUM_COLS),
        ("cat", ord_pipe, ALL_CAT_COLS),
    ])
    cat_indices = list(range(len(ALL_NUM_COLS), len(ALL_NUM_COLS) + len(ALL_CAT_COLS)))
    clf = HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.05,
        max_leaf_nodes=31,
        min_samples_leaf=30,
        l2_regularization=1.0,
        categorical_features=cat_indices,
        random_state=42,
    )
    return Pipeline([("prep", prep), ("clf", clf)])


def run_task3_comparison(clean_trips: pd.DataFrame) -> dict:
    """Train and evaluate all Task 3 models on the shared 80/20 chronological split."""
    train_df, val_df = preprocess.time_split(clean_trips, val_frac=0.2)
    y_tr = train_df["request_failed"].to_numpy(dtype=int)
    y_va = val_df["request_failed"].to_numpy(dtype=int)
    tid_va = val_df["trip_id"].to_numpy()

    # 1. Logistic Regression (scaled numeric + OHE)
    lr_pipe = Pipeline([
        ("prep", _make_ohe_preprocessor(ALL_NUM_COLS, ALL_CAT_COLS, scale_numeric=True)),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    lr_pipe.fit(train_df, y_tr)
    p_lr = lr_pipe.predict_proba(val_df)[:, 1]
    res_lr = local_k.evaluate_predictions(y_va, p_lr, tid_va)

    # 2. HistGradientBoostingClassifier
    hgb_pipe = make_hgb_pipeline()
    hgb_pipe.fit(train_df, y_tr)
    p_hgb = hgb_pipe.predict_proba(val_df)[:, 1]
    res_hgb = local_k.evaluate_predictions(y_va, p_hgb, tid_va)

    # 3. kNN fixed-k (scaled vs unscaled; k tuned on train-only inner split)
    knn_prep_scaled = local_k.make_knn_preprocessor(scale_numeric=True)
    X_tr_knn_s = knn_prep_scaled.fit_transform(train_df)
    X_va_knn_s = knn_prep_scaled.transform(val_df)
    best_k = local_k.select_best_fixed_k(X_tr_knn_s, y_tr, k_grid=local_k.DEFAULT_K_GRID)

    knn_s = KNeighborsClassifier(n_neighbors=best_k, n_jobs=1).fit(X_tr_knn_s, y_tr)
    p_knn_s = knn_s.predict_proba(X_va_knn_s)[:, 1]
    res_knn_s = local_k.evaluate_predictions(y_va, p_knn_s, tid_va)

    knn_prep_unscaled = local_k.make_knn_preprocessor(scale_numeric=False)
    X_tr_knn_u = knn_prep_unscaled.fit_transform(train_df)
    X_va_knn_u = knn_prep_unscaled.transform(val_df)
    knn_u = KNeighborsClassifier(n_neighbors=best_k, n_jobs=1).fit(X_tr_knn_u, y_tr)
    p_knn_u = knn_u.predict_proba(X_va_knn_u)[:, 1]
    res_knn_u = local_k.evaluate_predictions(y_va, p_knn_u, tid_va)

    if res_knn_s["auc"] >= res_knn_u["auc"]:
        knn_scaling = "scaled"
        res_knn = {"k": int(best_k), **res_knn_s}
    else:
        knn_scaling = "unscaled"
        res_knn = {"k": int(best_k), **res_knn_u}

    # 4. Local-k on the same chronological split + Task 5 forward resamples
    lk_study = local_k.run_local_k_study(clean_trips)
    res_lk = lk_study["validation_metrics"]

    # 5. MLPClassifier with early stopping (scaled vs unscaled)
    hidden = (64, 32)
    nn_s = Pipeline([
        ("prep", _make_ohe_preprocessor(NN_NUM_COLS, NN_CAT_COLS, scale_numeric=True)),
        ("clf", MLPClassifier(hidden_layer_sizes=hidden, early_stopping=True, max_iter=100, random_state=42)),
    ])
    nn_s.fit(train_df, y_tr)
    p_nn_s = nn_s.predict_proba(val_df)[:, 1]
    res_nn_s = local_k.evaluate_predictions(y_va, p_nn_s, tid_va)

    nn_u = Pipeline([
        ("prep", _make_ohe_preprocessor(NN_NUM_COLS, NN_CAT_COLS, scale_numeric=False)),
        ("clf", MLPClassifier(hidden_layer_sizes=hidden, early_stopping=True, max_iter=100, random_state=42)),
    ])
    nn_u.fit(train_df, y_tr)
    p_nn_u = nn_u.predict_proba(val_df)[:, 1]
    res_nn_u = local_k.evaluate_predictions(y_va, p_nn_u, tid_va)

    nn_decision = "deploy" if (res_nn_s["auc"] > res_hgb["auc"] + 0.005 and res_nn_s["recall_at_15"] > res_hgb["recall_at_15"] + 0.005) else "do_not_deploy"

    return {
        "validation": {
            "logistic": res_lr,
            "hgb": res_hgb,
            "knn_fixed": res_knn,
            "local_k": res_lk,
            "nn": {
                "auc": res_nn_s["auc"],
                "recall_at_15": res_nn_s["recall_at_15"],
                "hidden_layers": list(hidden),
                "early_stopping": True,
            },
        },
        "knn_scaling": knn_scaling,
        "knn_unscaled_metrics": res_knn_u,
        "nn_scaling": {
            "auc_scaled": res_nn_s["auc"],
            "auc_unscaled": res_nn_u["auc"],
        },
        "nn_full_metrics_scaled": res_nn_s,
        "nn_decision": nn_decision,
        "local_k_study": lk_study,
    }


def train_and_predict_holdout(
    clean_trips: pd.DataFrame,
    clean_recent: pd.DataFrame,
    clean_holdout: pd.DataFrame,
    model_path: str | Path = "final_model.joblib",
    predictions_path: str | Path = "holdout_predictions.csv",
) -> dict:
    """Estimate holdout recall on recent validation data, fit final HGB model, and score holdout."""
    # Estimate holdout-regime recall using chronological split of recent_labelled
    rec_tr, rec_va = preprocess.time_split(clean_recent, val_frac=0.5)
    est_train = pd.concat([clean_trips, rec_tr], ignore_index=True)
    est_weights = np.concatenate([
        np.ones(len(clean_trips), dtype=float),
        np.full(len(rec_tr), 2.0, dtype=float),
    ])
    est_model = make_hgb_pipeline()
    est_model.fit(est_train, est_train["request_failed"].to_numpy(dtype=int), clf__sample_weight=est_weights)
    p_rec_va = est_model.predict_proba(rec_va)[:, 1]
    recent_val_metrics = local_k.evaluate_predictions(
        rec_va["request_failed"].to_numpy(dtype=int),
        p_rec_va,
        rec_va["trip_id"].to_numpy(),
    )

    # Fit final model on all labelled data (trips + recent_labelled)
    full_train = pd.concat([clean_trips, clean_recent], ignore_index=True)
    full_weights = np.concatenate([
        np.ones(len(clean_trips), dtype=float),
        np.full(len(clean_recent), 2.0, dtype=float),
    ])
    final_model = make_hgb_pipeline()
    final_model.fit(
        full_train,
        full_train["request_failed"].to_numpy(dtype=int),
        clf__sample_weight=full_weights,
    )
    joblib.dump(final_model, model_path)

    p_hold = np.clip(final_model.predict_proba(clean_holdout)[:, 1], 0.0, 1.0)
    out_df = pd.DataFrame({
        "trip_id": clean_holdout["trip_id"].astype(int),
        "p_fail": np.round(p_hold, 6),
    })
    out_df.to_csv(predictions_path, index=False)

    return {
        "recent_val_metrics": recent_val_metrics,
        "self_reported_holdout_recall": recent_val_metrics["recall_at_15"],
        "n_holdout": int(len(out_df)),
        "p_fail_mean": round(float(out_df["p_fail"].mean()), 4),
        "p_fail_min": round(float(out_df["p_fail"].min()), 6),
        "p_fail_max": round(float(out_df["p_fail"].max()), 6),
    }


if __name__ == "__main__":
    data_dir = Path("CairoGo_pack_v03")
    trips = pd.read_csv(data_dir / "trips.csv")
    recent = pd.read_csv(data_dir / "recent_labelled.csv")
    holdout = pd.read_csv(data_dir / "holdout_inputs.csv")
    zones = pd.read_csv(data_dir / "zones.csv")
    customers = pd.read_csv(data_dir / "customers.csv")
    drivers = pd.read_csv(data_dir / "drivers.csv")

    clean_trips = preprocess.build_features(trips, zones, customers, drivers)
    clean_recent = preprocess.build_features(recent, zones, customers, drivers)
    clean_holdout = preprocess.build_features(holdout, zones, customers, drivers)

    t3 = run_task3_comparison(clean_trips)
    print("Task 3 validation:", t3["validation"])
    print("knn_scaling:", t3["knn_scaling"], "unscaled:", t3["knn_unscaled_metrics"])
    print("nn_scaling:", t3["nn_scaling"], "nn_decision:", t3["nn_decision"])
    print("local_k_block:", t3["local_k_study"]["local_k_block"])

    t3b = train_and_predict_holdout(clean_trips, clean_recent, clean_holdout)
    print("Task 3b holdout summary:", t3b)
