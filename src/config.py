"""
Central configuration for the Dating-App ML POC.

Defines:
- Path constants (data, plots, results, models) using pathlib for portability.
- The model registry MODELS used by metrics.py and main.py.
- Reproducibility seed.

No hardcoded absolute paths. All directories are created on import if missing.
"""
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
RANDOM_STATE: int = 42

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
# PROJECT_ROOT resolves to the repository root, regardless of where Python
# is launched from (works for `python scripts/main.py` and notebooks alike).
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

DATA_DIR: Path = PROJECT_ROOT / "data"
PLOTS_DIR: Path = PROJECT_ROOT / "plots"
RESULTS_DIR: Path = PROJECT_ROOT / "results"
MODELS_DIR: Path = PROJECT_ROOT / "models"

# Create any missing directories on import. Idempotent.
for _d in (DATA_DIR, PLOTS_DIR, RESULTS_DIR, MODELS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Working dataset
# ---------------------------------------------------------------------------
# V2 (engineered) is the production-candidate variant. It contains the
# engagement_score and age/swipe bands needed for the engineered-feature plot.
ORIGINAL_DATA_FILE: Path = DATA_DIR / "Dating App Dataset.csv"
ENGINEERED_DATA_FILE: Path = DATA_DIR / "variant2_engineered.csv"

# Target column name (renamed to a Python-safe identifier in the variant CSVs).
TARGET_COL: str = "Looking_For"

# Class order used everywhere downstream (figures, confusion matrices).
CLASSES = ["Casual Dating", "Long-term Relationship", "Friendship", "Marriage"]

# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------
# These are the three model families defended in Deliverable 3.
# Defaults are intentionally simple: D3 established that hyperparameter
# tuning would not move the needle on this dataset.
MODELS = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            max_iter=2000,
            C=1.0,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        )),
    ]),
    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    ),
    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=3,
        random_state=RANDOM_STATE,
    ),
}

# ---------------------------------------------------------------------------
# Plot output paths (exact filenames mandated by Deliverable 4)
# ---------------------------------------------------------------------------
PLOT_ORIGINAL: Path = PLOTS_DIR / "plot_original_target_distribution.png"
PLOT_ENGINEERED: Path = PLOTS_DIR / "plot_engineered_engagement_score.png"
PLOT_MODELS: Path = PLOTS_DIR / "plot_model_macro_f1_comparison.png"

# Results file consumed by the Streamlit app and the model-performance plot.
METRICS_FILE: Path = RESULTS_DIR / "model_metrics.csv"
