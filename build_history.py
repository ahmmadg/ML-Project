"""Build customer_history.csv (customer_id,completed_trips) for policy.py.

Usage:
    python build_history.py <your_CairoGo_pack_folder>

completed_trips = number of requests of that customer with request_failed == 0
in trips.csv + recent_labelled.csv.
"""
import os
import sys
import pandas as pd


def build_customer_history(
    pack_dir: str,
    output_path: str | None = None,
    include_recent: bool = True,
) -> pd.DataFrame:
    """Count completed trips (request_failed == 0) per customer_id."""
    frames = [pd.read_csv(os.path.join(pack_dir, "trips.csv"), usecols=["customer_id", "request_failed"])]
    if include_recent:
        frames.append(
            pd.read_csv(os.path.join(pack_dir, "recent_labelled.csv"), usecols=["customer_id", "request_failed"])
        )
    all_req = pd.concat(frames, ignore_index=True)
    completed = all_req[all_req["request_failed"] == 0]
    counts = (
        completed.groupby("customer_id", as_index=False)
        .size()
        .rename(columns={"size": "completed_trips"})
        .sort_values("customer_id")
        .reset_index(drop=True)
    )
    if output_path is not None:
        counts.to_csv(output_path, index=False)
    return counts


if __name__ == "__main__":
    pack = sys.argv[1]
    here = os.path.dirname(os.path.abspath(__file__))
    out_file = os.path.join(here, "customer_history.csv")
    build_customer_history(pack, output_path=out_file, include_recent=True)
    print("wrote customer_history.csv")
