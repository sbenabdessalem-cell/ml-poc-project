# Dating-App ML POC — Deliverables 4 & 5

Production-quality visualization workflow + Streamlit prototype on top of
the model-selection work from Deliverable 3. Predicts relationship intent
(`Looking For`) on the 500-row Dating-App dataset using three model
families: Logistic Regression, Random Forest, Gradient Boosting.

## Repo layout

```
data/      Raw and feature-engineered CSV datasets
plots/     Generated figures (D4 outputs land here)
results/   model_metrics.csv produced by the pipeline
models/    Reserved for serialized models (D5 roadmap item)
scripts/   Pipeline orchestrator and plotting script
src/       Library code (config, data, metrics, app)
```

## Quickstart

```bash
pip install -r requirements.txt

# Full pipeline + Streamlit dashboard (D5)
python scripts/main.py

# Pipeline only (CI-friendly, no Streamlit launch)
python scripts/main.py --no-app

# Just regenerate the 3 D4 plots
python scripts/generate_deliverable4_plots.py

# Just launch the Streamlit dashboard
streamlit run src/app.py
```

## Deliverable 4 — Visualization outputs

Three plots, exactly as required by the brief:

1. `plots/plot_original_target_distribution.png` — class balance of `Looking For`.
2. `plots/plot_engineered_engagement_score.png` — engagement_score violin by class.
3. `plots/plot_model_macro_f1_comparison.png` — macro-F1 across the 3 models.

## Deliverable 5 — Streamlit dashboard

A ten-section presentation-ready prototype:

1. Header — title + tagline
2. Business objective — Problem / Lever / Impact
3. Dataset overview — KPI cards + expandable feature list
4. Plots — D4 visualizations in tabs
5. Model story — three model cards
6. Metrics — headline KPIs + detailed table
7. Mock prediction demo — sidebar form + colored prediction card
8. Model interpretation — why confidence is low
9. Production roadmap — mock-to-real mapping
10. Footer

Backend prediction is mocked (rule-based). The roadmap section maps each
mock element to its production equivalent.

## Methodology highlights

- Stratified 80/20 split (`random_state=42`).
- Macro-F1 as primary metric; accuracy as secondary.
- Reference lines on every plot (random ≈ 0.25, most-frequent ≈ 0.11 macro-F1).
- Train-vs-test macro-F1 reported per model to make overfitting visible.
- Streamlit app uses `build_app()` as canonical entry, drops into the
  imposed repo structure without changes to `scripts/main.py`.
