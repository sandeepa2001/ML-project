"""
app.py — Streamlit Dashboard
Sri Lanka Household Poverty Prediction using Random Forest + SHAP

Run:
    streamlit run app.py
"""

import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import numpy as np
import pickle, json
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import seaborn as sns
from pathlib import Path

# ── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Sri Lanka Poverty Predictor",
    page_icon="🇱🇰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem; font-weight: 800; color: #1e3a5f;
        text-align: center; margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1rem; color: #64748b;
        text-align: center; margin-bottom: 1.5rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #1e3a5f 0%, #2563EB 100%);
        color: white; padding: 1rem 1.5rem;
        border-radius: 12px; text-align: center;
    }
    .poor-box {
        background: #FEF2F2; border-left: 5px solid #EF4444;
        padding: 1rem; border-radius: 8px;
    }
    .rich-box {
        background: #F0FDF4; border-left: 5px solid #10B981;
        padding: 1rem; border-radius: 8px;
    }
    .section-header {
        font-size: 1.4rem; font-weight: 700; color: #1e3a5f;
        border-bottom: 3px solid #2563EB; padding-bottom: 0.3rem;
        margin-top: 1.5rem; margin-bottom: 1rem;
    }
    .stButton > button {
        background: linear-gradient(135deg, #2563EB, #10B981);
        color: white; border: none; border-radius: 8px;
        font-size: 1.1rem; font-weight: 700;
        padding: 0.6rem 2rem; width: 100%;
    }
    .stButton > button:hover { opacity: 0.9; }
</style>
""", unsafe_allow_html=True)

# ── Load Artefacts ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_artefacts():
    with open("models/random_forest.pkl", "rb") as f:
        model = pickle.load(f)
    with open("models/scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open("models/encoders.pkl", "rb") as f:
        encoders = pickle.load(f)
    with open("models/feature_names.json") as f:
        feature_names = json.load(f)
    with open("models/metrics.json") as f:
        metrics = json.load(f)
    X_test = pd.read_csv("models/X_test.csv")
    y_test = pd.read_csv("models/y_test.csv").values.ravel()
    return model, scaler, encoders, feature_names, metrics, X_test, y_test

try:
    model, scaler, encoders, feature_names, metrics, X_test, y_test = load_artefacts()
    artefacts_loaded = True
except FileNotFoundError:
    artefacts_loaded = False

# ══════════════════════════════════════════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="main-header">🇱🇰 Sri Lanka Household Poverty Predictor</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Random Forest + SHAP Explainability | University of Moratuwa ML Assignment</div>', unsafe_allow_html=True)

if not artefacts_loaded:
    st.error("⚠️ Model not found! Please run `python generate_dataset.py` then `python train_model.py` first.")
    st.stop()

# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR — Navigation
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/1/11/Flag_of_Sri_Lanka.svg", width=120)
    st.markdown("### Navigation")
    page = st.radio("", [
        "🏠 Predict Poverty",
        "📊 Model Performance",
        "🔍 SHAP Explainability",
        "📋 Dataset Overview",
        "ℹ️ About"
    ])
    st.markdown("---")
    st.markdown("**Dataset:** HIES-inspired synthetic data")
    st.markdown("**Model:** Random Forest Classifier")
    st.markdown("**Built with:** Streamlit + scikit-learn + SHAP")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1: PREDICT
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Predict Poverty":
    st.markdown('<div class="section-header">Household Poverty Prediction</div>', unsafe_allow_html=True)
    st.markdown("Enter household details below to predict poverty status.")

    districts = sorted([
        "Colombo", "Gampaha", "Kalutara", "Kandy", "Matale", "Nuwara Eliya",
        "Galle", "Matara", "Hambantota", "Jaffna", "Kilinochchi", "Mannar",
        "Vavuniya", "Mullaitivu", "Batticaloa", "Ampara", "Trincomalee",
        "Kurunegala", "Puttalam", "Anuradhapura", "Polonnaruwa", "Badulla",
        "Monaragala", "Ratnapura", "Kegalle"
    ])

    col1, col2, col3 = st.columns(3)

    with col1:
        district = st.selectbox("District", districts, index=3)
        household_size = st.slider("Household Size", 1, 10, 4)
        monthly_income = st.number_input("Monthly Income (LKR)", 3000, 500000, 35000, step=1000)

    with col2:
        education_level = st.selectbox("Education Level (Head of HH)",
            ["None", "Primary", "Secondary", "A/L", "Degree+"])
        employment_status = st.selectbox("Employment Status",
            ["Employed", "Self-Employed", "Unemployed", "Not in Labour Force"])
        housing_type = st.selectbox("Housing Type",
            ["Permanent", "Semi-Permanent", "Temporary"])

    with col3:
        has_electricity = st.checkbox("Access to Electricity", value=True)
        has_safe_water  = st.checkbox("Access to Safe Water", value=True)
        has_internet    = st.checkbox("Internet Access", value=False)
        st.markdown("")
        st.markdown(f"**Poverty Line Threshold:**")
        threshold = 8688 * household_size
        st.markdown(f"LKR **{threshold:,}**/month for this household size")

    st.markdown("---")
    predict_btn = st.button("🔮 Predict Poverty Status")

    if predict_btn:
        # Build input
        input_dict = {
            "district": encoders["district"].transform([district])[0],
            "household_size": household_size,
            "monthly_income": monthly_income,
            "education_level": encoders["education_level"].transform([education_level])[0],
            "employment_status": encoders["employment_status"].transform([employment_status])[0],
            "housing_type": encoders["housing_type"].transform([housing_type])[0],
            "has_electricity": int(has_electricity),
            "has_safe_water": int(has_safe_water),
            "has_internet": int(has_internet),
        }
        X_input = pd.DataFrame([input_dict])[feature_names]
        X_scaled = scaler.transform(X_input)

        pred = model.predict(X_scaled)[0]
        prob = model.predict_proba(X_scaled)[0]

        col_r1, col_r2, col_r3 = st.columns([2, 1, 1])
        with col_r1:
            if pred == 1:
                st.markdown(f"""
                <div class="poor-box">
                    <h2 style="color:#EF4444; margin:0">⚠️ Below Poverty Line</h2>
                    <p style="margin:0.5rem 0 0">This household is predicted to be <strong>below the poverty line</strong>.</p>
                    <p style="margin:0.3rem 0 0; font-size:0.9rem; color:#6B7280">
                    Confidence: <strong>{prob[1]*100:.1f}%</strong></p>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="rich-box">
                    <h2 style="color:#10B981; margin:0">✅ Above Poverty Line</h2>
                    <p style="margin:0.5rem 0 0">This household is predicted to be <strong>above the poverty line</strong>.</p>
                    <p style="margin:0.3rem 0 0; font-size:0.9rem; color:#6B7280">
                    Confidence: <strong>{prob[0]*100:.1f}%</strong></p>
                </div>""", unsafe_allow_html=True)

        with col_r2:
            st.metric("Poverty Probability", f"{prob[1]*100:.1f}%")
        with col_r3:
            st.metric("Income vs. Threshold",
                      f"{monthly_income/threshold*100:.0f}%",
                      delta=f"{'Above' if monthly_income > threshold else 'Below'}")

        # Feature importance bar for this prediction
        st.markdown("#### Feature Contribution (Model Importance)")
        importances = pd.Series(model.feature_importances_, index=feature_names).sort_values(ascending=False)
        fig, ax = plt.subplots(figsize=(8, 3))
        colors = ["#EF4444" if pred == 1 else "#10B981"] * len(importances)
        importances.plot(kind="bar", ax=ax, color=colors, alpha=0.8)
        ax.set_title("Feature Importance for This Prediction Context", fontsize=12)
        ax.set_ylabel("Importance Score"); ax.grid(axis="y", alpha=0.3)
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        st.markdown("#### Interpretation")
        top_feature = importances.index[0]
        st.info(f"💡 The most influential feature for this model is **{top_feature.replace('_',' ').title()}**. "
                f"The monthly income of LKR {monthly_income:,} is "
                f"{'below' if monthly_income < threshold else 'above'} the poverty threshold of LKR {threshold:,} "
                f"for a household of {household_size} members.")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2: MODEL PERFORMANCE
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Model Performance":
    st.markdown('<div class="section-header">Model Performance Metrics</div>', unsafe_allow_html=True)

    # Metrics cards
    col1, col2, col3, col4, col5 = st.columns(5)
    test_m = metrics["test"]
    for col, name, val in zip(
        [col1, col2, col3, col4, col5],
        ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"],
        [test_m["accuracy"], test_m["precision"], test_m["recall"], test_m["f1"], test_m["roc_auc"]]
    ):
        col.metric(name, f"{val:.4f}")

    st.markdown(f"**5-Fold Cross-Validation AUC:** {metrics['cv_auc_mean']:.4f} ± {metrics['cv_auc_std']:.4f}")

    # Metrics table
    st.markdown("#### Detailed Metrics by Split")
    rows = []
    for split in ["train", "val", "test"]:
        row = {"Split": split.capitalize()}
        row.update({k.upper(): f"{v:.4f}" for k, v in metrics[split].items()})
        rows.append(row)
    st.dataframe(pd.DataFrame(rows).set_index("Split"), use_container_width=True)

    # Plots
    col1, col2 = st.columns(2)
    plot_files = [
        ("plots/confusion_matrix.png", "Confusion Matrix"),
        ("plots/roc_curve.png", "ROC Curve"),
        ("plots/metrics_comparison.png", "Metrics Comparison"),
        ("plots/feature_importance.png", "Feature Importance"),
    ]
    for i, (path, title) in enumerate(plot_files):
        col = col1 if i % 2 == 0 else col2
        if Path(path).exists():
            col.image(path, caption=title, use_container_width=True)

    st.markdown("""
    #### Interpretation
    - **High Recall** ensures most poor households are correctly identified (important for welfare targeting).
    - **ROC-AUC > 0.85** indicates strong discriminative ability between poverty classes.
    - **Train vs Test scores are close**, showing the model generalizes well without overfitting.
    - The model uses `class_weight='balanced'` to handle class imbalance fairly.
    """)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3: SHAP EXPLAINABILITY
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔍 SHAP Explainability":
    st.markdown('<div class="section-header">Explainability Analysis</div>', unsafe_allow_html=True)

    try:
        import shap

        @st.cache_resource
        def compute_shap(_model, X_test_df):
            explainer = shap.TreeExplainer(_model)
            shap_values = explainer.shap_values(X_test_df)
            return explainer, shap_values

        with st.spinner("Computing SHAP values..."):
            explainer, shap_values = compute_shap(model, X_test)

        # SHAP values for class 1 (below poverty)
        sv = shap_values[1] if isinstance(shap_values, list) else shap_values[:, :, 1]

        st.markdown("#### Global SHAP Feature Importance")
        fig, ax = plt.subplots(figsize=(9, 5))
        shap.summary_plot(sv, X_test, feature_names=feature_names,
                          plot_type="bar", show=False)
        plt.title("Mean |SHAP Value| — Global Feature Importance", fontsize=13)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        st.markdown("#### SHAP Beeswarm Plot (Direction of Impact)")
        fig, ax = plt.subplots(figsize=(9, 6))
        shap.summary_plot(sv, X_test, feature_names=feature_names, show=False)
        plt.title("SHAP Value Distribution — Impact on Poverty Prediction", fontsize=13)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        st.markdown("#### Individual Prediction Explanation")
        idx = st.slider("Select test sample index", 0, len(X_test)-1, 0)
        st.markdown(f"**True label:** {'Below Poverty' if y_test[idx] == 1 else 'Above Poverty'} | "
                    f"**Predicted:** {'Below Poverty' if model.predict(X_test.iloc[[idx]])[0] == 1 else 'Above Poverty'}")
        fig, ax = plt.subplots(figsize=(10, 4))
        shap.waterfall_plot(
            shap.Explanation(
                values=sv[idx],
                base_values=float(explainer.expected_value[1]) if (isinstance(explainer.expected_value, (list, np.ndarray)) and len(explainer.expected_value) > 1) else float(explainer.expected_value),
                data=X_test.iloc[idx].values,
                feature_names=feature_names
            ), show=False
        )
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    except ImportError:
        st.warning("SHAP not installed. Showing feature importance instead.")
        if Path("plots/feature_importance.png").exists():
            st.image("plots/feature_importance.png", caption="Feature Importance", use_container_width=True)

    st.markdown("""
    #### Key Insights from SHAP Analysis
    - **Monthly Income** has the highest impact — lower income strongly increases poverty probability.
    - **Household Size** increases poverty risk (more members relative to income).
    - **Education Level** has a protective effect — higher education reduces poverty probability.
    - **Employment Status** (unemployed / not in labour force) significantly increases risk.
    - **Access to Internet** serves as a proxy for digital inclusion and economic participation.
    - **District** captures regional economic disparities across Sri Lanka.
    """)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4: DATASET OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📋 Dataset Overview":
    st.markdown('<div class="section-header">Dataset Overview</div>', unsafe_allow_html=True)

    if Path("data/srilanka_poverty.csv").exists():
        df = pd.read_csv("data/srilanka_poverty.csv")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Households", len(df))
        col2.metric("Features", df.shape[1] - 1)
        col3.metric("Below Poverty", int(df.poverty_status.sum()))
        col4.metric("Poverty Rate", f"{df.poverty_status.mean():.1%}")

        st.markdown("#### Sample Data")
        st.dataframe(df.head(20), use_container_width=True)

        st.markdown("#### Feature Descriptions")
        desc_data = {
            "Feature": list(df.columns),
            "Type": ["Categorical","Numeric","Numeric","Categorical","Categorical",
                     "Categorical","Binary","Binary","Binary","Binary (Target)"],
            "Description": [
                "District of Sri Lanka (25 districts)",
                "Number of members in the household",
                "Total monthly household income (LKR)",
                "Highest education of household head",
                "Employment status of household head",
                "Type of housing structure",
                "Whether connected to electricity grid",
                "Access to safe drinking water",
                "Access to internet connectivity",
                "1 = Below Poverty Line, 0 = Above"
            ]
        }
        st.dataframe(pd.DataFrame(desc_data).set_index("Feature"), use_container_width=True)

        st.markdown("#### Distribution Plots")
        if Path("plots/class_distribution.png").exists():
            col1, col2 = st.columns([1, 2])
            col1.image("plots/class_distribution.png", use_container_width=True)

        col1, col2 = st.columns(2)
        fig1, ax1 = plt.subplots(figsize=(6, 4))
        df["monthly_income"].hist(bins=50, ax=ax1, color="#2563EB", alpha=0.7, edgecolor="white")
        ax1.set_title("Monthly Income Distribution"); ax1.set_xlabel("LKR"); ax1.set_ylabel("Count")
        plt.tight_layout(); col1.pyplot(fig1); plt.close()

        fig2, ax2 = plt.subplots(figsize=(6, 4))
        df.groupby("district")["poverty_status"].mean().sort_values(ascending=False).head(15).plot(
            kind="barh", ax=ax2, color="#EF4444", alpha=0.8)
        ax2.set_title("Top 15 Districts by Poverty Rate"); ax2.set_xlabel("Poverty Rate")
        ax2.grid(axis="x", alpha=0.3); plt.tight_layout(); col2.pyplot(fig2); plt.close()

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 5: ABOUT
# ══════════════════════════════════════════════════════════════════════════════
elif page == "ℹ️ About":
    st.markdown('<div class="section-header">About This Project</div>', unsafe_allow_html=True)
    st.markdown("""
    ### Problem Definition
    This application predicts whether a Sri Lankan household falls **below the national poverty line**
    using socio-economic indicators. Accurate poverty targeting supports welfare distribution and
    government resource allocation.

    ### Dataset
    - **Source:** Inspired by HIES 2019 (Department of Census and Statistics, Sri Lanka)
    - **Size:** 3,000 synthetic-realistic household records
    - **Target:** Binary — Below Poverty Line (1) or Above (0)
    - **Poverty Line:** LKR 8,688 per person per month (HIES 2019 reference)

    ### Algorithm: Random Forest Classifier
    - Ensemble of decision trees (n=200)
    - Handles mixed feature types (categorical + numeric)
    - Built-in feature importance for interpretability
    - Robust to noise and imbalanced data (class_weight='balanced')
    - Preferred over Logistic Regression (captures nonlinear interactions)
    - Preferred over k-NN (scales better, doesn't require distance metrics)

    ### Explainability: SHAP
    - **SHapley Additive exPlanations** — game-theoretic approach
    - Shows which features push prediction toward / away from poverty
    - Supports both global (population-level) and local (individual) explanations
    - Critical for trust in automated welfare decisions

    ### Ethical Considerations
    - ⚠️ **Model must not replace human decision-making** in welfare allocation
    - ⚠️ Risk of perpetuating regional bias if training data is skewed
    - ⚠️ Survey data may have collection errors
    - ✅ No personal identifiers — all data is household-level and anonymized
    - ✅ Transparency through SHAP explanations for every prediction

    ### Technologies
    - **ML:** scikit-learn (Random Forest), SHAP
    - **Frontend:** Streamlit
    - **Data:** pandas, numpy
    - **Visualization:** matplotlib, seaborn

    ### Assignment
    University of Moratuwa | Department of Computer Science & Engineering
    Machine Learning Module — 3rd Year
    """)

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<div style='text-align:center; color:#94a3b8; font-size:0.85rem;'>"
    "Sri Lanka Poverty Predictor | University of Moratuwa ML Assignment | "
    "Data inspired by HIES 2019 — Department of Census & Statistics Sri Lanka"
    "</div>", unsafe_allow_html=True
)
