# CairoGo Project (Pack v03)

- **Team ID (Leader):** `20236103`
- **Private GitHub Repository:** https://github.com/ahmmadg/ML-Project

## Team Work Split
- **Member A — Moneer (`20236103`, Leader — Data + Pipeline):**
  - Task 1 (Data audit: join loss, unit shift `2026-08-27`, leakage removal, confounding `zone_type`) — done (`preprocess.py`, `results.json`, `team_analysis.ipynb`)
  - Task 2 (Missingness / MNAR analysis & chronological `time_split`) — done (`preprocess.py`, `results.json`, `team_analysis.ipynb`)
  - Task 6 (Recent-period investigation: `recall_before_fix=0.1595` → `recall_after_fix=0.6513`) — done (`results.json`, `team_analysis.ipynb`)
  - Task 8 (`predict.py` standalone predictor + `lookups/`) — done (`predict.py`, `lookups/`)
- **Member B — Ahmed (`20236003` — Modeling):**
  - Task 3 (Model comparison: Logistic Regression, `HistGradientBoostingClassifier`, fixed-`k` kNN scaled vs. unscaled, `Local-k`, `MLPClassifier` scaled vs. unscaled with early stopping) — done (`modeling.py`, `results.json`, `team_analysis.ipynb`)
  - Task 3b (Final `HistGradientBoostingClassifier` model `final_model.joblib`, `holdout_predictions.csv`, `self_reported_holdout_recall`) — done (`modeling.py`, `holdout_predictions.csv`, `results.json`, `team_analysis.ipynb`)
  - Task 5 (From-scratch `LocalKNNClassifier`, 5 forward-in-time resamples, `mean_k_by_zone_type`, 3 failure analyses) — done (`local_k.py`, `results.json`, `team_analysis.ipynb`)
  - Task 7 (Text reviews: `MultinomialNB` vs. `LinearSVC` TF-IDF pipelines and 5 genuine disagreements) — done (`reviews_nlp.py`, `results.json`, `team_analysis.ipynb`)
- **Member C (Decisions + Delivery):**
  - Task 4 (Customer segmentation via K-means `k=5` on `log_trips`, `mean_fare`, `night_share`, `cash_share`; `segments.csv`, silhouette `0.3178`, stability ARI `0.9982`) — done (`segmentation.py`, `segments.csv`, `results.json`, `team_analysis.ipynb`)
  - Part 2 (`build_history.py`, `customer_history.csv`, `DECISION_RULES.json`, `policy.py`, `decisions.csv`, and validation analyses in `decision_analysis.py`, `results.json`, `team_analysis.ipynb`) — done
  - Part 3 (`service/` FastAPI + Dockerfile + pinned requirements + `test_request.py`; `dashboard/` Streamlit app + `summary.json` + `dashboard.png`) — done

## Final Model & Decision Policy Summary
- **Selected model:** `HistGradientBoostingClassifier` with native categorical splits (`max_iter=200`, `learning_rate=0.05`, `max_leaf_nodes=31`, `min_samples_leaf=30`, `l2_regularization=1.0`), trained on cleaned `trips.csv` + `recent_labelled.csv` (2x sample weight on `recent_labelled.csv`) via `preprocess.build_features`.
- **Saved model artifact:** `final_model.joblib` (trained with `scikit-learn==1.8.0` to match `PREDICT_CONTRACT.md` / `service/requirements.txt`).
- **Selected decision policy (`proposed`):** Budget-aware Lagrangian shadow-price policy (`policy.py`), which prices EGP budget consumption per request so moderate-margin requests step down from `OFFER_INCENTIVE` (30 EGP) to `REASSIGN_DRIVER` (15 EGP) or `CONTACT_CUSTOMER` (5 EGP). On the 2,879 public holdout requests (simulated under `DECISION_RULES.json`, not observed profit), `proposed` uses all 431 dispatch capacity slots at 8,225 EGP cost (under the 8,637 EGP budget) and achieves **9,330.72 EGP** estimated simulated benefit—outperforming `no_action` (0.00 EGP), `top_risk_contact` (3,638.30 EGP), and `cost_aware` (8,824.69 EGP, which exhausts budget after 295 actions).
- **Operational recommendation:** Deploy `HistGradientBoostingClassifier` with the `proposed` budget-aware policy; apply isotonic calibration (which lowers validation Brier score from `0.0847` to `0.0772`) for probability-sensitive thresholds; do not override request-level model scores with coarse segment priors (validation segment test shows `no_difference`: `-34.50 +/- 61.74` EGP); and target offline ops interventions toward `midtown` (highest validation miss rate outside top 15%: `0.9245`) and Cluster 2 late-night short-hop riders (`28.1%` historical failure rate).
