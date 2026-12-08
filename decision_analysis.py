"""Part 2 validation analyses and public-holdout summary for CairoGo V4.

Computes all fields required for results.json['decision'] without touching any
holdout labels:
  - public_holdout: 4 baselines (no_action, top_risk_contact, cost_aware, proposed)
  - segments_analysis: trips-trained model evaluated on recent_labelled with
    trips-only customer history (segments vs no-segments + 200-resample bootstrap),
    plus public-holdout segment_table (including cluster = -1 for unseen customers)
  - calibration: isotonic & Platt scaling evaluated out-of-sample on chronological
    second half of recent_labelled
  - uncertainty: 200-resample bootstrap 95% CI for validation recall@15%
  - error_by_group: miss rate outside top 15% by pickup_zone_type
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
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

import build_history
import local_k
import modeling
import policy
import preprocess


def _simulated_benefit(y_true: np.ndarray, actions: np.ndarray, loss: np.ndarray) -> np.ndarray:
    """Simulated benefit under published assumptions using true binary outcomes y_true."""
    effs = np.array([float(policy.EFF[a]) for a in actions], dtype=float)
    costs = np.array([float(policy.COST[a]) for a in actions], dtype=float)
    return y_true.astype(float) * effs * loss.astype(float) - costs


def run_decision_analyses(
    data_dir: str | Path,
    holdout_predictions_path: str | Path = "holdout_predictions.csv",
    decisions_path: str | Path = "decisions.csv",
    segments_path: str | Path = "segments.csv",
    customer_history_path: str | Path = "customer_history.csv",
    n_bootstrap: int = 200,
    seed: int = 42,
) -> dict:
    """Compute public holdout baselines and validation-set decision diagnostics."""
    data_dir = Path(data_dir)
    trips = pd.read_csv(data_dir / "trips.csv")
    recent = pd.read_csv(data_dir / "recent_labelled.csv")
    holdout = pd.read_csv(data_dir / "holdout_inputs.csv")
    zones = pd.read_csv(data_dir / "zones.csv")
    customers = pd.read_csv(data_dir / "customers.csv")
    drivers = pd.read_csv(data_dir / "drivers.csv")

    segments_df = pd.read_csv(segments_path)
    hist_full = pd.read_csv(customer_history_path).set_index("customer_id").completed_trips
    holdout_preds = pd.read_csv(holdout_predictions_path)
    holdout_dec = pd.read_csv(decisions_path)

    # 1. Public holdout baselines & segment table
    p_hold = holdout[["trip_id"]].merge(holdout_preds, on="trip_id", how="left")["p_fail"].to_numpy(float)
    _, loss_hold = policy.est_loss(holdout, hist_full)

    est_benefit_baselines = {}
    proposed_actions = None
    for name in ("no_action", "top_risk_contact", "cost_aware", "proposed"):
        acts = policy.POLICIES[name](holdout, p_hold, loss_hold)
        policy.check(holdout, acts)
        ben = sum(
            0.0 if a == "NO_ACTION" else float(policy.eib([p_hold[i]], [loss_hold[i]], a)[0])
            for i, a in enumerate(acts)
        )
        est_benefit_baselines[name] = round(float(ben), 2)
        if name == "proposed":
            proposed_actions = acts

    public_holdout = {
        "n_requests": int(len(holdout)),
        "capacity": int(policy.capacity(len(holdout))),
        "budget": float(policy.budget(len(holdout))),
        "n_actions": int(sum(a != "NO_ACTION" for a in proposed_actions)),
        "total_cost": float(sum(policy.COST[a] for a in proposed_actions)),
        "est_benefit": est_benefit_baselines,
    }

    hold_seg = (
        holdout[["trip_id", "customer_id"]]
        .merge(holdout_dec[["trip_id", "action", "est_loss"]], on="trip_id", how="left")
        .merge(segments_df, on="customer_id", how="left")
    )
    hold_seg["cluster"] = hold_seg["cluster"].fillna(-1).astype(int)
    hold_seg["actioned"] = (hold_seg["action"] != "NO_ACTION").astype(float)
    seg_table = []
    for cid, grp in hold_seg.groupby("cluster", sort=True):
        seg_table.append(
            {
                "cluster": int(cid),
                "n_requests": int(len(grp)),
                "mean_est_loss": round(float(grp["est_loss"].mean()), 2),
                "share_actioned": round(float(grp["actioned"].mean()), 4),
            }
        )

    # 2. Validation model (trained on trips.csv ONLY, evaluated on recent_labelled.csv)
    clean_trips = preprocess.build_features(trips, zones, customers, drivers)
    clean_recent = preprocess.build_features(recent, zones, customers, drivers)

    val_model = modeling.make_hgb_pipeline()
    val_model.fit(clean_trips, clean_trips["request_failed"].to_numpy(dtype=int))
    p_recent = np.clip(val_model.predict_proba(clean_recent)[:, 1], 0.0, 1.0)
    y_recent = clean_recent["request_failed"].to_numpy(dtype=int)
    tid_recent = clean_recent["trip_id"].to_numpy()

    # Trips-only customer history (strictly pre-recent)
    trips_hist = build_history.build_customer_history(str(data_dir), output_path=None, include_recent=False)
    trips_hist_series = trips_hist.set_index("customer_id")["completed_trips"]
    _, loss_recent = policy.est_loss(recent, trips_hist_series)

    # 3. Segments vs no-segments policy comparison on recent_labelled
    acts_no_seg = policy.proposed(recent, p_recent, loss_recent)
    policy.check(recent, acts_no_seg)
    sim_no_seg_vec = _simulated_benefit(y_recent, acts_no_seg, loss_recent)

    # Segment-informed policy: blend model p_fail with segment empirical failure rate from trips.csv
    seg_rates = (
        trips[["customer_id", "request_failed"]]
        .merge(segments_df, on="customer_id", how="left")
        .groupby("cluster")["request_failed"]
        .mean()
        .to_dict()
    )
    overall_fail = float(trips["request_failed"].mean())
    rec_clusters = (
        recent[["customer_id"]]
        .merge(segments_df, on="customer_id", how="left")["cluster"]
        .fillna(-1)
        .astype(int)
    )
    seg_prior = rec_clusters.map(lambda c: seg_rates.get(int(c), overall_fail)).to_numpy(dtype=float)
    p_recent_seg = np.clip(0.85 * p_recent + 0.15 * seg_prior, 0.0, 1.0)

    acts_with_seg = policy.proposed(recent, p_recent_seg, loss_recent)
    policy.check(recent, acts_with_seg)
    sim_with_seg_vec = _simulated_benefit(y_recent, acts_with_seg, loss_recent)

    sim_without_total = float(sim_no_seg_vec.sum())
    sim_with_total = float(sim_with_seg_vec.sum())
    diff_point = sim_with_total - sim_without_total

    rng = np.random.default_rng(seed)
    n_rec = len(recent)
    boot_diffs = np.empty(n_bootstrap, dtype=float)
    for b in range(n_bootstrap):
        idx = rng.integers(0, n_rec, size=n_rec)
        boot_diffs[b] = float(sim_with_seg_vec[idx].sum() - sim_no_seg_vec[idx].sum())
    diff_std = float(np.std(boot_diffs, ddof=1))

    if diff_point > 2.0 * diff_std:
        seg_claim = "helps"
    elif diff_point < -2.0 * diff_std:
        seg_claim = "hurts"
    else:
        seg_claim = "no_difference"

    if seg_claim == "no_difference":
        seg_expl = (
            f"Blending trips-derived segment failure priors (0.15 weight) into validation probabilities on recent_labelled "
            f"changed simulated benefit from {sim_without_total:.2f} EGP to {sim_with_total:.2f} EGP "
            f"(difference {diff_point:+.2f} EGP vs 2*std={2*diff_std:.2f} EGP), yielding no statistically significant difference "
            f"because the HGB model and completed-trip loss formula already capture customer risk and value."
        )
    elif seg_claim == "helps":
        seg_expl = (
            f"Blending trips-derived segment failure priors into validation probabilities on recent_labelled "
            f"improved simulated benefit from {sim_without_total:.2f} EGP to {sim_with_total:.2f} EGP "
            f"(difference {diff_point:+.2f} EGP > 2*std={2*diff_std:.2f} EGP), because segment-level failure rates "
            f"refine risk ranking among borderline high-risk requests."
        )
    else:
        seg_expl = (
            f"Blending trips-derived segment failure priors into validation probabilities on recent_labelled "
            f"reduced simulated benefit from {sim_without_total:.2f} EGP to {sim_with_total:.2f} EGP "
            f"(difference {diff_point:+.2f} EGP < -2*std={-2*diff_std:.2f} EGP), because coarse segment priors "
            f"dilute the sharper request-level probabilities from HGB."
        )

    # 4. Calibration on chronological split of recent_labelled (50% fit, 50% eval)
    ordered_rec = clean_recent.sort_values(["request_ts", "trip_id"]).reset_index(drop=True)
    p_ord = val_model.predict_proba(ordered_rec)[:, 1]
    y_ord = ordered_rec["request_failed"].to_numpy(dtype=int)
    mid = len(ordered_rec) // 2
    p_fit, y_fit = p_ord[:mid], y_ord[:mid]
    p_eval, y_eval = p_ord[mid:], y_ord[mid:]

    brier_before = float(brier_score_loss(y_eval, p_eval))
    iso = IsotonicRegression(out_of_bounds="clip").fit(p_fit, y_fit)
    p_eval_iso = np.clip(iso.predict(p_eval), 0.0, 1.0)
    brier_iso = float(brier_score_loss(y_eval, p_eval_iso))

    platt = LogisticRegression(random_state=seed).fit(p_fit.reshape(-1, 1), y_fit)
    p_eval_platt = platt.predict_proba(p_eval.reshape(-1, 1))[:, 1]
    brier_platt = float(brier_score_loss(y_eval, p_eval_platt))

    if brier_iso <= brier_platt:
        cal_method = "isotonic"
        brier_after = brier_iso
    else:
        cal_method = "platt_sigmoid"
        brier_after = brier_platt

    # 5. Uncertainty (bootstrap CI for recall@15% on recent_labelled)
    point_recall = float(local_k.compute_recall_at_15(y_recent, p_recent, tid_recent))
    boot_recalls = np.empty(n_bootstrap, dtype=float)
    for b in range(n_bootstrap):
        idx = rng.integers(0, n_rec, size=n_rec)
        boot_recalls[b] = local_k.compute_recall_at_15(y_recent[idx], p_recent[idx], tid_recent[idx])
    ci_low, ci_high = np.percentile(boot_recalls, [2.5, 97.5])

    # 6. Error by group (miss rate outside top 15% per pickup_zone_type on recent_labelled)
    cap_rec = policy.capacity(n_rec)
    top_idx = policy.order(p_recent, tid_recent)[:cap_rec]
    flagged = np.zeros(n_rec, dtype=bool)
    flagged[top_idx] = True

    miss_rate = {}
    for zt in sorted(clean_recent["pickup_zone_type"].dropna().unique()):
        mask_fail = (clean_recent["pickup_zone_type"].to_numpy() == zt) & (y_recent == 1)
        n_fail = int(mask_fail.sum())
        n_missed = int((mask_fail & ~flagged).sum())
        miss_rate[str(zt)] = round(float(n_missed / n_fail), 4) if n_fail > 0 else 0.0
    worst_group = max(miss_rate, key=miss_rate.get)

    decision_block = {
        "rules_version": "V4",
        "policy_name": "budget_lagrangian",
        "public_holdout": public_holdout,
        "segments_analysis": {
            "validation": "trips-trained HGB on recent_labelled with trips-only customer history",
            "policy_without_segments_sim": round(sim_without_total, 2),
            "policy_with_segments_sim": round(sim_with_total, 2),
            "difference": round(diff_point, 2),
            "difference_std": round(diff_std, 2),
            "claim": seg_claim,
            "explanation": seg_expl,
            "segment_table": seg_table,
        },
        "calibration": {
            "method": cal_method,
            "split": "chronological first 50% of recent_labelled to fit, second 50% to evaluate",
            "brier_before": round(brier_before, 4),
            "brier_after": round(brier_after, 4),
        },
        "uncertainty": {
            "metric": "recall_at_15",
            "point": round(point_recall, 4),
            "ci_low": round(float(ci_low), 4),
            "ci_high": round(float(ci_high), 4),
            "method": "bootstrap",
            "n_resamples": int(n_bootstrap),
        },
        "error_by_group": {
            "group": "pickup_zone_type",
            "miss_rate": miss_rate,
            "worst_group": worst_group,
        },
    }
    return {
        "decision": decision_block,
        "calibration_detail": {
            "brier_before": round(brier_before, 4),
            "brier_isotonic": round(brier_iso, 4),
            "brier_platt": round(brier_platt, 4),
        },
    }


if __name__ == "__main__":
    import json
    pack = Path("CairoGo_pack_v03") if Path("CairoGo_pack_v03").exists() else Path("team_data/CairoGo_pack_v03")
    res = run_decision_analyses(pack)
    print(json.dumps(res, indent=2))
