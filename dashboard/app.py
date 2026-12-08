"""CairoGo Operations Dashboard (Part 3, Streamlit).

Run from the team repository root:
    streamlit run dashboard/app.py

Reads only local team files (results.json, decisions.csv, segments.csv,
dashboard/summary.json) with no internet dependencies.
"""
from __future__ import annotations

import json
import os
import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rd = lambda f: os.path.join(ROOT, f)

res = json.load(open(rd("results.json"), encoding="utf-8")) if os.path.exists(rd("results.json")) else {}
dec = (
    pd.read_csv(rd("decisions.csv"))
    if os.path.exists(rd("decisions.csv"))
    else pd.DataFrame(columns=["trip_id", "action", "p_fail", "completed_trips", "est_loss", "est_benefit"])
)
seg = (
    pd.read_csv(rd("segments.csv"))
    if os.path.exists(rd("segments.csv"))
    else pd.DataFrame(columns=["customer_id", "cluster"])
)
summ = json.load(open(rd("dashboard/summary.json"), encoding="utf-8")) if os.path.exists(rd("dashboard/summary.json")) else {}

st.set_page_config(page_title="CairoGo Operations Dashboard", layout="wide")
st.title("CairoGo Operations - Failure Risk & Recommended Actions")
st.warning(
    "SIMULATED ESTIMATE ONLY: All monetary benefit figures are simulated estimates under "
    "published management assumptions (DECISION_RULES.json), NOT observed real-world profit."
)

# Top KPI row
n_req = summ.get("n_requests", len(dec))
n_act = summ.get("n_actions", int((dec["action"] != "NO_ACTION").sum()) if len(dec) else 0)
cap = summ.get("capacity", int(0.15 * n_req))
tot_cost = summ.get("total_cost", 0.0)
budget = summ.get("budget", 3.0 * n_req)
est_ben = summ.get("est_benefit_total", float(dec["est_benefit"].sum()) if len(dec) else 0.0)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Holdout Requests", f"{n_req:,}")
c2.metric("Capacity Used (<=15%)", f"{n_act} / {cap}")
c3.metric("Budget Used (EGP)", f"{tot_cost:,.0f} / {budget:,.0f}")
c4.metric("Est. Benefit (Simulated)", f"{est_ben:,.2f} EGP")

# 1. Risk summary and model comparison
st.header("1. Failure-Risk Summary & Chronological Model Comparison")
col_m1, col_m2 = st.columns([2, 1])
with col_m1:
    val = res.get("validation", {})
    model_rows = []
    for name, m in val.items():
        if isinstance(m, dict) and "auc" in m:
            model_rows.append(
                {
                    "Model": name,
                    "AUC": m.get("auc"),
                    "Recall@15%": m.get("recall_at_15"),
                    "Brier": m.get("brier"),
                    "Cost (t=0.2)": m.get("cost"),
                }
            )
    if model_rows:
        st.dataframe(pd.DataFrame(model_rows), hide_index=True)

with col_m2:
    est_recall = res.get("self_reported_holdout_recall")
    cal = res.get("decision", {}).get("calibration", {})
    unc = res.get("decision", {}).get("uncertainty", {})
    err_g = res.get("decision", {}).get("error_by_group", {})
    st.markdown(
        f"""
- **Selected Model:** `HistGradientBoostingClassifier` (`final_model.joblib`)
- **Estimated Holdout Recall@15%:** `{est_recall}`
- **Recent Validation Recall@15% (95% CI):** `{unc.get('point')}` `[{unc.get('ci_low')}, {unc.get('ci_high')}]`
- **Isotonic Calibration (Brier):** `{cal.get('brier_before')}` -> `{cal.get('brier_after')}`
- **Highest Validation Miss Rate:** `{err_g.get('worst_group')}` (`{err_g.get('miss_rate', {}).get(err_g.get('worst_group'))}`)
"""
    )

# 2. Requests to act on first + 3. Recommended actions & budget
col_left, col_right = st.columns([3, 2])
with col_left:
    st.header("2. Prioritized Requests to Act On First")
    top_req = (
        dec[dec["action"] != "NO_ACTION"]
        .sort_values(["est_benefit", "trip_id"], ascending=[False, True])
        .head(12)
    )
    st.dataframe(top_req, hide_index=True)

with col_right:
    st.header("3. Recommended Actions & Simulated Baselines")
    act_counts = summ.get("actions_by_type", dec["action"].value_counts().to_dict())
    act_df = pd.DataFrame(
        [{"Action": k, "Requests": v} for k, v in act_counts.items()]
    ).set_index("Action")
    st.bar_chart(act_df)

    eb = (res.get("decision", {}).get("public_holdout", {}) or {}).get("est_benefit", {})
    if eb:
        eb_df = pd.DataFrame(
            [{"Policy": k, "Est. Simulated Benefit (EGP)": v} for k, v in eb.items()]
        )
        st.dataframe(eb_df, hide_index=True)

# 4. Customer segments
st.header("4. Customer Segments & Decision Impact")
seg_meta = res.get("segmentation", {})
seg_interp = res.get("segment_interpretations", {})
seg_analysis = res.get("decision", {}).get("segments_analysis", {})
seg_table = seg_analysis.get("segment_table", [])

col_s1, col_s2 = st.columns([1, 1])
with col_s1:
    st.caption(
        f"K-means (k={seg_meta.get('k')}, features={seg_meta.get('features')}, "
        f"silhouette={seg_meta.get('silhouette')}, stability ARI={seg_meta.get('stability_ari')})"
    )
    if seg_table:
        st.dataframe(pd.DataFrame(seg_table), hide_index=True)
with col_s2:
    for cid in sorted(seg_interp, key=lambda x: int(x)):
        st.markdown(f"- **Cluster {cid}:** {seg_interp[cid]}")
    st.info(
        f"**Validation Segment Test (`{seg_analysis.get('claim')}`):** "
        f"Without segments = {seg_analysis.get('policy_without_segments_sim')} EGP vs. "
        f"With segments = {seg_analysis.get('policy_with_segments_sim')} EGP "
        f"(diff = {seg_analysis.get('difference')} +/- {seg_analysis.get('difference_std')} EGP)."
    )

# 5. Operational recommendation
st.header("5. Operational Recommendation")
st.success(
    "Deploy the `HistGradientBoostingClassifier` paired with the budget-aware Lagrangian policy (`proposed`): "
    "instead of spending the 8,637 EGP budget on 295 expensive incentives (`cost_aware`, 8,824.69 EGP simulated benefit), "
    "it shifts moderate-margin requests to `REASSIGN_DRIVER` (117 trips) and `CONTACT_CUSTOMER` (118 trips) alongside "
    "high-value `OFFER_INCENTIVE` interventions (196 trips). This uses all 431 dispatch slots within budget (8,225 EGP) "
    "and lifts simulated incremental benefit to 9,330.72 EGP (+506.03 EGP over `cost_aware`), while focusing offline "
    "ops review on midtown and late-night short-hop trips (Cluster 2, 28.1% historical failure rate)."
)
