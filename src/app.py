"""
Streamlit dashboard — Dating Intent Prediction ML POC.

Deliverable 5 mock-up. Communicates the business objective, dataset story,
model performance, and a mock prediction demo. Backend prediction is mocked
(rule-based) — the brief explicitly requests a mock-up rather than a wired
model. A real model can be slotted in later by replacing `_mock_predict`.

The canonical entry point is `build_app()`, called by both `main()` and
`scripts/main.py`. Page config is set at module import as required by
Streamlit.

Run:
    streamlit run src/app.py            # direct
    python scripts/main.py              # full pipeline + Streamlit
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

# Make `src.*` resolvable when the app is launched via `streamlit run src/app.py`.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (  # noqa: E402
    CLASSES,
    METRICS_FILE,
    PLOT_ENGINEERED,
    PLOT_MODELS,
    PLOT_ORIGINAL,
)

# ---------------------------------------------------------------------------
# Page config MUST be the very first Streamlit command of the script.
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Dating Intent Prediction — ML POC",
    page_icon="💛",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Constants / palette
# ---------------------------------------------------------------------------
INTENT_COLORS = {
    "Casual Dating":            "#E07A5F",
    "Long-term Relationship":   "#3D5A80",
    "Friendship":               "#81B29A",
    "Marriage":                 "#F2CC8F",
}

INTENT_ACTIONS = {
    "Casual Dating": (
        "Prioritize candidates seeking casual or short-term connections. "
        "Surface lifestyle-driven matches over commitment-driven ones. "
        "Avoid pushing this user to premium long-term subscription tiers."
    ),
    "Long-term Relationship": (
        "Surface candidates with compatible long-term intent. "
        "Suggest profile-completeness nudges to improve match quality. "
        "Strong candidate for premium subscription targeting."
    ),
    "Friendship": (
        "Activate friendship-mode UI (less aggressive romantic framing). "
        "Recommend social-event features and group activities. "
        "Avoid casual-dating recommendations which feel intrusive here."
    ),
    "Marriage": (
        "Prioritize users with explicit long-term or marriage intent. "
        "Highlight verified profiles and compatibility-survey users. "
        "High-value retention segment — invest in personalized outreach."
    ),
}

INTERESTS = ["Cooking", "Hiking", "Movies", "Music", "Reading", "Sports", "Travel"]
OCCUPATIONS = [
    "Artist", "Business Owner", "Doctor", "Engineer",
    "Entrepreneur", "Social Media Influencer", "Student", "Teacher",
]
EDUCATION = ["High School", "Bachelor's Degree", "Master's Degree", "Ph.D."]
FREQUENCY = ["Monthly", "Weekly", "Daily"]
CHILDREN = ["No", "Yes", "Maybe"]
GENDERS = ["Female", "Male"]


# ---------------------------------------------------------------------------
# Section 1 — Header
# ---------------------------------------------------------------------------
def _section_header() -> None:
    st.title("💛 Dating Intent Prediction — ML Proof of Concept")
    st.markdown(
        "<p style='font-size:1.1rem; color:#555; margin-top:-0.5rem;'>"
        "Predicting relationship intent to reduce mismatch and improve "
        "dating-app recommendations."
        "</p>",
        unsafe_allow_html=True,
    )
    st.divider()


# ---------------------------------------------------------------------------
# Section 2 — Business objective
# ---------------------------------------------------------------------------
def _section_business_objective() -> None:
    st.header("1. Business objective")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("##### 🎯 The problem")
        st.markdown(
            "Intent mismatch is the single largest driver of churn on dating "
            "apps. A user seeking Marriage shown Casual profiles disengages; "
            "the reverse is equally true."
        )

    with col2:
        st.markdown("##### 🔧 The lever")
        st.markdown(
            "Predict each user's relationship intent from their profile and "
            "behavior — even before they declare it, or to validate the "
            "declaration against actual usage signals."
        )

    with col3:
        st.markdown("##### 📈 The impact")
        st.markdown(
            "Better candidate generation, smarter onboarding (pre-filled "
            "intent field), targeted retention campaigns, and behavioral "
            "consistency checks for bad-faith profiles."
        )

    st.divider()


# ---------------------------------------------------------------------------
# Section 3 — Dataset overview
# ---------------------------------------------------------------------------
def _section_dataset_overview() -> None:
    st.header("2. Dataset overview")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Users", "500", help="Rows in the curated dataset.")
    col2.metric("Target classes", "4", help="Casual / Long-term / Friendship / Marriage.")
    col3.metric("Features", "11", help="One identifier + 10 model features.")
    col4.metric("Missing values", "0", help="Dataset is clean as delivered.")

    with st.expander("See feature list and known limitations"):
        st.markdown(
            "**Continuous features:** Age (18–35), Height (4.8–6.1 ft), "
            "Swiping History (0–100).\n\n"
            "**Ordinal features:** Education Level (4 levels), Frequency of "
            "Usage (Monthly / Weekly / Daily).\n\n"
            "**Categorical features:** Gender (2), Children (Yes / No / Maybe), "
            "Occupation (8), Interests (multi-label across 7 categories).\n\n"
            "**Target:** Looking For — 4 classes, max/min ratio = 1.22 "
            "(mild imbalance, macro-F1 used directly without resampling)."
        )
        st.warning(
            "⚠️ **Known limitation.** Statistical testing in earlier "
            "deliverables (D2) showed that no individual feature has a "
            "significant association with the target (all Cramér's V < 0.14, "
            "all ANOVA p-values > 0.10). The dataset appears to be "
            "synthetically generated with weak feature-target signal. This "
            "shapes how every result below should be read."
        )

    st.divider()


# ---------------------------------------------------------------------------
# Section 4 — Plots from Deliverable 4
# ---------------------------------------------------------------------------
def _show_plot(path: Path, caption: str) -> None:
    if path.exists():
        st.image(str(path), caption=caption, use_container_width=True)
    else:
        st.warning(
            f"📉 Plot `{path.name}` not found. Run "
            "`python scripts/generate_deliverable4_plots.py` (or "
            "`python scripts/main.py`) to generate it."
        )


def _section_plots() -> None:
    st.header("3. Data and model visualizations")
    tab1, tab2, tab3 = st.tabs([
        "Target distribution", "Engineered feature", "Model performance"
    ])

    with tab1:
        _show_plot(
            PLOT_ORIGINAL,
            "Target classes are mildly imbalanced — macro-F1 is the correct primary metric.",
        )
    with tab2:
        _show_plot(
            PLOT_ENGINEERED,
            "engagement_score distributions overlap across all four classes — engineered feature is interpretable but carries weak predictive signal.",
        )
    with tab3:
        _show_plot(
            PLOT_MODELS,
            "All three models cluster near the random-guess floor; tree models show severe train-test overfitting gaps.",
        )

    st.divider()


# ---------------------------------------------------------------------------
# Section 5 — Model story
# ---------------------------------------------------------------------------
def _section_model_story() -> None:
    st.header("4. The three models")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("##### 🧮 Logistic Regression")
        st.markdown(
            "**Role:** interpretable baseline.\n\n"
            "Linear decision boundaries, native per-class coefficients, "
            "calibrated probabilities, and the smallest train-test gap of "
            "the three. Cannot capture interactions without explicit "
            "feature engineering, but its inductive bias matches the (low) "
            "signal available in this dataset."
        )

    with col2:
        st.markdown("##### 🌲 Random Forest")
        st.markdown(
            "**Role:** non-linear exploratory benchmark.\n\n"
            "Captures interactions and thresholds automatically; no scaling "
            "required. On this dataset reaches train-F1 = 1.000 — a textbook "
            "overfitting signature. Marginally leads on test macro-F1 but "
            "the lead is within fold-to-fold variance."
        )

    with col3:
        st.markdown("##### 🚀 Gradient Boosting")
        st.markdown(
            "**Role:** performance-oriented candidate.\n\n"
            "Sequential error correction, the strongest model family on "
            "structured tabular data in general. On this dataset, fails to "
            "outperform the alternatives because there is no signal to "
            "exploit; produces the most uniform per-class error profile."
        )

    st.divider()


# ---------------------------------------------------------------------------
# Section 6 — Metrics
# ---------------------------------------------------------------------------
def _load_metrics() -> Optional[pd.DataFrame]:
    if not METRICS_FILE.exists():
        return None
    return pd.read_csv(METRICS_FILE)


def _section_metrics() -> None:
    st.header("5. Model performance")

    metrics = _load_metrics()
    if metrics is None:
        st.info(
            "ℹ️ `results/model_metrics.csv` is not available. Run "
            "`python scripts/main.py --no-app` first to generate it, then "
            "refresh this page."
        )
        st.divider()
        return

    best = metrics.sort_values("macro_f1", ascending=False).iloc[0]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric(
        "Best model (test macro-F1)",
        best["model"],
        f"{best['macro_f1']:.3f}",
    )
    col2.metric(
        "Best test accuracy",
        f"{metrics['accuracy'].max():.3f}",
        help="Best of the 3 models. Compare against the most-frequent baseline of 27.5%.",
    )
    col3.metric(
        "Stratified random floor",
        "0.250",
        help="Expected macro-F1 of a random classifier on this class distribution.",
    )
    col4.metric(
        "Most-frequent baseline",
        "0.108",
        help="Macro-F1 of a classifier that always predicts the most common class.",
    )

    st.markdown("##### Detailed metrics table")
    st.dataframe(
        metrics.style.format({
            "accuracy": "{:.3f}",
            "macro_f1": "{:.3f}",
            "macro_precision": "{:.3f}",
            "macro_recall": "{:.3f}",
            "train_macro_f1": "{:.3f}",
        }).highlight_max(subset=["macro_f1"], color="#FFF3B0"),
        use_container_width=True,
        hide_index=True,
    )
    st.caption(
        "Macro-F1 is the primary metric. The `train_macro_f1` column "
        "exposes the train-test gap — Random Forest reaches 1.000 on "
        "training, indicating memorization rather than learning."
    )

    st.divider()


# ---------------------------------------------------------------------------
# Section 7 — Mock prediction demo
# ---------------------------------------------------------------------------
def _mock_predict(profile: dict) -> dict:
    """Rule-based mock prediction.

    Deterministic and roughly aligned with what a real model would do on
    real data (older + has children + daily usage → Marriage; younger +
    high swipe → Casual; etc.). Returns confidence between 30% and 50%,
    reflecting the actual confidence regime of the trained models on this
    weak-signal dataset.

    Replace this function with a call to a serialized model loaded from
    `models/` when one becomes available.
    """
    scores = {c: 1.0 for c in CLASSES}

    # Age: older skews toward commitment, younger toward casual / friendship.
    if profile["age"] >= 30:
        scores["Marriage"] += 1.2
        scores["Long-term Relationship"] += 0.6
        scores["Casual Dating"] -= 0.6
    elif profile["age"] <= 22:
        scores["Casual Dating"] += 0.8
        scores["Friendship"] += 0.6
        scores["Marriage"] -= 0.8

    # Children "Yes" → strongly toward Marriage / Long-term.
    if profile["children"] == "Yes":
        scores["Marriage"] += 1.0
        scores["Long-term Relationship"] += 0.6
        scores["Casual Dating"] -= 0.5

    # Swiping intensity: very high → Casual; very low → Friendship.
    if profile["swiping"] >= 75:
        scores["Casual Dating"] += 0.9
        scores["Marriage"] -= 0.4
    elif profile["swiping"] <= 25:
        scores["Friendship"] += 0.6

    # Frequency: Daily users tilt toward LTR / Marriage; Monthly toward Friendship.
    if profile["frequency"] == "Daily":
        scores["Long-term Relationship"] += 0.5
        scores["Marriage"] += 0.3
    elif profile["frequency"] == "Monthly":
        scores["Friendship"] += 0.4

    # Interests: rich profile → LTR / Marriage tilt; sparse → Casual.
    n_int = len(profile["interests"])
    if n_int >= 5:
        scores["Long-term Relationship"] += 0.4
    elif n_int <= 2:
        scores["Casual Dating"] += 0.3

    # Education tilt.
    if profile["education"] in ["Master's Degree", "Ph.D."]:
        scores["Long-term Relationship"] += 0.3

    # Softmax to probabilities.
    exp_scores = {k: math.exp(v) for k, v in scores.items()}
    total = sum(exp_scores.values())
    probs = {k: v / total for k, v in exp_scores.items()}

    # Compress toward uniform to match the real model's low-confidence regime.
    uniform = 0.25
    blend = 0.4
    probs = {k: uniform + blend * (v - uniform) for k, v in probs.items()}
    s = sum(probs.values())
    probs = {k: v / s for k, v in probs.items()}

    top_class = max(probs, key=probs.get)

    # Surface the rules that fired most strongly as "explanatory factors".
    factors = []
    if profile["age"] >= 30:
        factors.append(f"Age {profile['age']} (older user)")
    elif profile["age"] <= 22:
        factors.append(f"Age {profile['age']} (younger user)")
    if profile["children"] == "Yes":
        factors.append("Has children")
    if profile["swiping"] >= 75:
        factors.append(f"Very high swipe count ({profile['swiping']})")
    elif profile["swiping"] <= 25:
        factors.append(f"Low swipe count ({profile['swiping']})")
    if profile["frequency"] == "Daily":
        factors.append("Daily app usage")
    if n_int >= 5:
        factors.append(f"Rich profile ({n_int} interests)")
    if not factors:
        factors = ["No single feature dominates — prediction is near-uniform"]

    return {
        "intent": top_class,
        "confidence": probs[top_class],
        "probs": probs,
        "factors": factors[:3],
        "action": INTENT_ACTIONS[top_class],
    }


def _render_prediction_card(result: dict) -> None:
    intent = result["intent"]
    color = INTENT_COLORS[intent]
    confidence_pct = result["confidence"] * 100

    st.markdown(
        f"""
        <div style='
            padding: 1.5rem;
            border-radius: 10px;
            background: linear-gradient(135deg, {color}22 0%, {color}11 100%);
            border-left: 6px solid {color};
            margin-bottom: 1rem;
        '>
            <div style='font-size:0.85rem; color:#666; text-transform:uppercase; letter-spacing:1px;'>
                Predicted relationship intent
            </div>
            <div style='font-size:2rem; font-weight:700; color:#222; margin-top:0.3rem;'>
                {intent}
            </div>
            <div style='font-size:1rem; color:#444; margin-top:0.5rem;'>
                Confidence: <strong>{confidence_pct:.1f}%</strong>
                &nbsp;•&nbsp; <em>Low-confidence regime — see model interpretation below</em>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns([1, 1])
    with col_left:
        st.markdown("##### Probability per class")
        for cls in CLASSES:
            prob = result["probs"][cls]
            st.markdown(
                f"<div style='display:flex; align-items:center; margin:0.3rem 0;'>"
                f"<div style='width:200px; font-size:0.9rem;'>{cls}</div>"
                f"<div style='flex:1; background:#eee; border-radius:4px; height:18px; overflow:hidden;'>"
                f"<div style='width:{prob*100:.1f}%; background:{INTENT_COLORS[cls]}; "
                f"height:100%;'></div></div>"
                f"<div style='width:60px; text-align:right; font-size:0.9rem; "
                f"margin-left:0.5rem;'><strong>{prob*100:.1f}%</strong></div>"
                f"</div>",
                unsafe_allow_html=True,
            )

    with col_right:
        st.markdown("##### Top explanatory factors")
        for f in result["factors"]:
            st.markdown(f"- {f}")

    st.markdown("##### 💡 Recommended business action")
    st.info(result["action"])


def _section_prediction_demo() -> None:
    st.header("6. Mock prediction demo")
    st.caption(
        "Fill in a user profile in the sidebar, then click **Predict**. "
        "Prediction logic is rule-based for this mock-up — the section 8 "
        "roadmap covers wiring a real model in."
    )

    st.sidebar.header("👤 User profile")
    st.sidebar.caption("Mock inputs for the prediction demo.")

    with st.sidebar.form(key="profile_form"):
        age = st.slider("Age", 18, 35, 26)
        gender = st.selectbox("Gender", GENDERS)
        height = st.slider("Height (feet)", 4.8, 6.1, 5.5, step=0.1)
        children = st.selectbox("Children", CHILDREN)
        education = st.selectbox("Education level", EDUCATION, index=1)
        occupation = st.selectbox("Occupation", OCCUPATIONS, index=3)
        swiping = st.slider("Swiping history (total swipes)", 0, 100, 50)
        frequency = st.selectbox("Frequency of usage", FREQUENCY, index=1)
        interests = st.multiselect(
            "Interests", INTERESTS, default=["Travel", "Movies", "Music"],
        )
        submit = st.form_submit_button(
            "🔮 Predict relationship intent", use_container_width=True
        )

    if not submit and "last_prediction" not in st.session_state:
        st.info(
            "👈 Fill in the profile in the sidebar and click "
            "**Predict relationship intent** to see a mock prediction here."
        )
        st.divider()
        return

    if submit:
        profile = {
            "age": age, "gender": gender, "height": height,
            "children": children, "education": education,
            "occupation": occupation, "swiping": swiping,
            "frequency": frequency, "interests": interests,
        }
        st.session_state["last_prediction"] = _mock_predict(profile)

    _render_prediction_card(st.session_state["last_prediction"])
    st.divider()


# ---------------------------------------------------------------------------
# Section 8 — Model interpretation
# ---------------------------------------------------------------------------
def _section_interpretation() -> None:
    st.header("7. Model interpretation — why confidence is low")

    with st.expander("Why predictions hover around 30–45% confidence", expanded=False):
        st.markdown(
            "On a 4-class problem, a confident model would push its top "
            "predicted probability above 60–70%. On this dataset, all three "
            "trained models produce maximum probabilities clustered between "
            "25% (random) and 45% — they are telling us they do not know."
        )
        st.markdown(
            "**Why?** Deliverable 2's statistical testing showed that no "
            "feature in the dataset has a meaningful univariate association "
            "with the target. The dataset appears to be synthetic and "
            "weakly informative. Models cannot find signal that is not there."
        )

    with st.expander("Why this model should not be deployed yet"):
        st.markdown(
            "- **Predictions are not better than random** on the held-out "
            "test set (best macro-F1 = 0.26 vs random 0.25).\n"
            "- **Confidence does not separate correct from incorrect "
            "predictions** — a confidence threshold cannot be used as a "
            "safety filter.\n"
            "- **Tree models memorize the training set** (train F1 = 1.000) "
            "without generalizing.\n"
            "- Deploying these predictions into matching, onboarding, or "
            "retention logic would produce recommendations indistinguishable "
            "from random — but with the appearance of personalization, "
            "which is worse than honest randomness."
        )

    with st.expander("What production data would change the picture"):
        st.markdown(
            "- **More rows** (10k–100k users) would surface weak effects "
            "that are invisible at n=500.\n"
            "- **Real behavioral features** the current dataset lacks: "
            "session duration, message-response rate, photo upload count, "
            "swipe-to-match ratio, time since signup.\n"
            "- **Match outcomes** — feedback signal that lets us train on "
            "actual match success rather than self-declared intent.\n"
            "- **Free-text bio embeddings** — a real intent classifier "
            "would lean heavily on bio content; the current model is "
            "blind to it."
        )
    st.divider()


# ---------------------------------------------------------------------------
# Section 9 — Roadmap
# ---------------------------------------------------------------------------
def _section_roadmap() -> None:
    st.header("8. Production roadmap")
    st.caption("Plan for replacing every mock element with the real pipeline.")

    roadmap = [
        ("🔌 Connect form inputs to preprocessing",
         "Wire the sidebar form to the same preprocessing pipeline used "
         "in training (StandardScaler, ordinal/one-hot encoders), via "
         "a serialized sklearn Pipeline."),
        ("📦 Load trained model from models/",
         "Persist the selected model (Logistic Regression in current "
         "recommendation) with joblib to `models/best_model.joblib`. "
         "Load lazily in `_mock_predict`, fall back to mock if absent."),
        ("🔁 Apply identical feature engineering",
         "engagement_score, age bands, swipe bands, interest_count — all "
         "computed on the fly from form inputs to match training-time "
         "feature space exactly."),
        ("📊 Real probability scores + calibration",
         "Replace softmax-compressed mock probabilities with real "
         "`predict_proba()` outputs. Add isotonic calibration if RF / GB "
         "is the final model."),
        ("🧠 Explainability — SHAP / coefficients",
         "If LogReg is deployed: surface signed per-class coefficients. "
         "If RF / GB: add tree SHAP and show top-3 SHAP values per "
         "prediction. Replace the rule-based 'factors' list."),
        ("📈 Track performance over time",
         "Log every prediction + (eventually) the user's actual stated "
         "intent. Monitor macro-F1 weekly and trigger retraining when "
         "drift exceeds threshold."),
        ("⚖️ Fairness checks",
         "Disaggregated macro-F1 by Gender and Age band, automated in CI. "
         "Block deployment if any subgroup gap exceeds 0.05."),
    ]

    for title, body in roadmap:
        with st.expander(title):
            st.markdown(body)

    st.divider()


# ---------------------------------------------------------------------------
# Section 10 — Footer
# ---------------------------------------------------------------------------
def _section_footer() -> None:
    st.markdown(
        "<div style='text-align:center; color:#888; padding:1rem; "
        "font-size:0.85rem; font-style:italic;'>"
        "Prototype mock-up — backend prediction logic to be connected in final implementation."
        "<br>"
        "Albert School × Mines Paris–PSL · Bachelor Data &amp; Business · Dating App ML POC"
        "</div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Public entry point (DO NOT RENAME — required by scripts/main.py and brief)
# ---------------------------------------------------------------------------
def build_app() -> None:
    """Render the full Streamlit dashboard. Canonical entry point."""
    _section_header()
    _section_business_objective()
    _section_dataset_overview()
    _section_plots()
    _section_model_story()
    _section_metrics()
    _section_prediction_demo()
    _section_interpretation()
    _section_roadmap()
    _section_footer()


# Allows `streamlit run src/app.py`.
if __name__ == "__main__":
    build_app()
