# CairoGo Project (Pack v03)

Team ID: `20236103`

## Team Work Split
- **Member A (Data + Pipeline):**
  - Task 1 (Data audit: join loss, unit shift `2026-08-27`, leakage removal, confounding `zone_type`) — done (`preprocess.py`, `results.json`, `team_analysis.ipynb`)
  - Task 2 (Missingness / MNAR analysis & chronological `time_split`) — done (`preprocess.py`, `results.json`, `team_analysis.ipynb`)
  - Task 6 (Recent-period investigation) — pending
  - Task 8 (`predict.py` standalone predictor) — pending
- **Member B (Modeling):**
  - Task 3 (Model comparison: Logistic Regression, `HistGradientBoostingClassifier`, fixed-`k` kNN scaled vs. unscaled, `Local-k`, `MLPClassifier` scaled vs. unscaled with early stopping) — done (`modeling.py`, `results.json`, `team_analysis.ipynb`)
  - Task 3b (Final `HistGradientBoostingClassifier` model `final_model.joblib`, `holdout_predictions.csv`, `self_reported_holdout_recall`) — done (`modeling.py`, `holdout_predictions.csv`, `results.json`, `team_analysis.ipynb`)
  - Task 5 (From-scratch `LocalKNNClassifier`, 5 forward-in-time resamples, `mean_k_by_zone_type`, 3 failure analyses) — done (`local_k.py`, `results.json`, `team_analysis.ipynb`)
  - Task 7 (Text reviews: `MultinomialNB` vs. `LinearSVC` TF-IDF pipelines and 5 genuine disagreements) — done (`reviews_nlp.py`, `results.json`, `team_analysis.ipynb`)
- **Member C (Decisions + Delivery):**
  - Task 4 (Customer segmentation), Part 2 (`policy.py`, `decisions.csv`, `decision` block), Part 3 (`service/`, `dashboard/`) — pending

## Final Model Summary (Member B)
- Selected model: `HistGradientBoostingClassifier` with native categorical splits (`max_iter=200`, `learning_rate=0.05`, `max_leaf_nodes=31`, `min_samples_leaf=30`, `l2_regularization=1.0`), trained on cleaned `trips.csv` + `recent_labelled.csv` (2x sample weight on `recent_labelled.csv`) via `preprocess.build_features`.
- Saved model artifact: `final_model.joblib` (trained with `scikit-learn==1.8.0` to match `PREDICT_CONTRACT.md` / `service_starter/requirements.txt`).
