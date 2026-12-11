"""Standalone reproducible predictor for CairoGo (Task 8).

Contract (PREDICT_CONTRACT.md):
    python predict.py --input in.csv --output out.csv
Reads only local saved model (final_model.joblib) and small metadata lookups
(lookups/zones.csv, lookups/customers.csv, lookups/drivers.csv).
"""
from __future__ import annotations

import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

import preprocess

ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Score CairoGo ride requests.")
    parser.add_argument("--input", required=True, help="Path to input CSV.")
    parser.add_argument("--output", required=True, help="Path to output CSV.")
    args = parser.parse_args()

    raw_df = pd.read_csv(args.input)
    lookups_dir = ROOT / "lookups"
    zones = pd.read_csv(lookups_dir / "zones.csv")
    customers = pd.read_csv(lookups_dir / "customers.csv")
    drivers = pd.read_csv(lookups_dir / "drivers.csv")

    features = preprocess.build_features(
        raw_df,
        zones_df=zones,
        customers_df=customers,
        drivers_df=drivers,
        fix_zones=True,
        fix_unit_shift=True,
    )

    model = joblib.load(ROOT / "final_model.joblib")
    p_fail = np.clip(model.predict_proba(features)[:, 1], 0.0, 1.0)

    out_df = pd.DataFrame({
        "trip_id": raw_df["trip_id"].astype(int),
        "p_fail": np.round(p_fail, 6),
    })
    out_df.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
