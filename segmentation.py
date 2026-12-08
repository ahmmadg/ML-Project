"""Customer segmentation (Task 4) for CairoGo (Pack v03).

Builds one customer profile row per customer in trips.csv, scales features,
fits K-means (k=5 selected via silhouette and stability across 2 <= k <= 10),
writes segments.csv (customer_id,cluster), and returns summary diagnostics.
"""
from __future__ import annotations

import os
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

import preprocess

SEGMENT_FEATURES = ["log_trips", "mean_fare", "night_share", "cash_share"]
STABILITY_SEEDS = (42, 0, 1, 2, 3)


def build_customer_profiles(trips_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate one profile row per unique customer present in trips.csv."""
    cleaned = preprocess.clean_requests(trips_df, fix_zones=True, fix_unit_shift=True, drop_leakage=True)
    cleaned["is_cash"] = (cleaned["payment_method"] == "cash").astype(float)

    profiles = (
        cleaned.groupby("customer_id", as_index=False)
        .agg(
            n_trips=("trip_id", "count"),
            mean_fare=("est_fare", "mean"),
            night_share=("is_night", "mean"),
            cash_share=("is_cash", "mean"),
            fail_rate=("request_failed", "mean"),
            mean_distance_km=("distance_km", "mean"),
        )
        .sort_values("customer_id")
        .reset_index(drop=True)
    )
    profiles["log_trips"] = np.log1p(profiles["n_trips"].astype(float))
    return profiles


def evaluate_k_grid(
    X_scaled: np.ndarray,
    k_values: range = range(2, 11),
    seeds: tuple[int, ...] = STABILITY_SEEDS,
) -> list[dict]:
    """Evaluate silhouette, stability ARI, and cluster size shares for candidate k."""
    rows = []
    for k in k_values:
        labels_by_seed = [
            KMeans(n_clusters=k, random_state=s, n_init=20).fit_predict(X_scaled)
            for s in seeds
        ]
        sil = float(silhouette_score(X_scaled, labels_by_seed[0]))
        aris = [
            adjusted_rand_score(labels_by_seed[i], labels_by_seed[j])
            for i in range(len(seeds))
            for j in range(i + 1, len(seeds))
        ]
        shares = np.bincount(labels_by_seed[0], minlength=k) / len(X_scaled)
        rows.append(
            {
                "k": int(k),
                "silhouette": round(sil, 4),
                "stability_ari": round(float(np.mean(aris)), 4),
                "min_share": round(float(shares.min()), 4),
                "max_share": round(float(shares.max()), 4),
                "valid_shares": bool((shares.min() >= 0.02) and (shares.max() <= 0.80)),
            }
        )
    return rows


def run_task4_segmentation(
    trips_df: pd.DataFrame,
    k: int = 5,
    output_path: str | Path | None = "segments.csv",
) -> dict:
    """Fit customer segmentation on trips.csv, save segments.csv, and return metadata."""
    profiles = build_customer_profiles(trips_df)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(profiles[SEGMENT_FEATURES].to_numpy(dtype=float))

    k_grid_diagnostics = evaluate_k_grid(X_scaled)

    labels_by_seed = [
        KMeans(n_clusters=k, random_state=s, n_init=20).fit_predict(X_scaled)
        for s in STABILITY_SEEDS
    ]
    labels = labels_by_seed[0]
    sil = float(silhouette_score(X_scaled, labels))
    aris = [
        adjusted_rand_score(labels_by_seed[i], labels_by_seed[j])
        for i in range(len(STABILITY_SEEDS))
        for j in range(i + 1, len(STABILITY_SEEDS))
    ]
    stability_ari = float(np.mean(aris))

    profiles["cluster"] = labels.astype(int)
    if output_path is not None:
        profiles[["customer_id", "cluster"]].to_csv(output_path, index=False)

    summary_df = (
        profiles.groupby("cluster", as_index=False)
        .agg(
            n_customers=("customer_id", "count"),
            mean_trips=("n_trips", "mean"),
            mean_log_trips=("log_trips", "mean"),
            mean_fare=("mean_fare", "mean"),
            night_share=("night_share", "mean"),
            cash_share=("cash_share", "mean"),
            fail_rate=("fail_rate", "mean"),
        )
        .sort_values("cluster")
        .reset_index(drop=True)
    )
    summary_df["share_pct"] = 100.0 * summary_df["n_customers"] / len(profiles)

    stats = {int(r["cluster"]): r for _, r in summary_df.iterrows()}
    names = {
        0: "Occasional Daytime Cash Riders",
        1: "Frequent Daytime Commuters",
        2: "Late-Night Short-Hop Riders",
        3: "Digital-First Occasional Riders",
        4: "Premium Long-Haul Digital Riders",
    }
    interpretations = {}
    for cid in sorted(stats):
        r = stats[cid]
        interpretations[str(cid)] = (
            f"{names.get(cid, f'Segment {cid}')} ({int(r['n_customers'])} customers, "
            f"{r['share_pct']:.1f}%) average {r['mean_trips']:.2f} trips, "
            f"{r['mean_fare']:.1f} EGP fare, {100.0 * r['night_share']:.1f}% night rides, "
            f"{100.0 * r['cash_share']:.1f}% cash payments, and a {100.0 * r['fail_rate']:.1f}% failure rate."
        )

    segmentation_block = {
        "method": "kmeans",
        "k": int(k),
        "features": list(SEGMENT_FEATURES),
        "scaled": True,
        "silhouette": round(sil, 4),
        "stability_ari": round(stability_ari, 4),
        "stability_method": "mean pairwise ARI across 5 random seeds (42, 0, 1, 2, 3)",
    }

    return {
        "profiles": profiles,
        "summary_df": summary_df,
        "k_grid_diagnostics": k_grid_diagnostics,
        "segmentation": segmentation_block,
        "segment_interpretations": interpretations,
    }


if __name__ == "__main__":
    data_dir = Path("CairoGo_pack_v03") if Path("CairoGo_pack_v03").exists() else Path("team_data/CairoGo_pack_v03")
    trips = pd.read_csv(data_dir / "trips.csv")
    res = run_task4_segmentation(trips, k=5, output_path="segments.csv")
    print("Segmentation block:", res["segmentation"])
    print("\nCluster profiles:")
    print(res["summary_df"].round(3).to_string(index=False))
    print("\nInterpretations:")
    for cid, text in res["segment_interpretations"].items():
        print(f"  {cid}: {text}")
