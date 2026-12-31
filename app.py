
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from huggingface_hub import hf_hub_download

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Bank Marketing Intelligence",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# 2. PROFESSIONAL DASHBOARD STYLING
# =====================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background-color: #0b1120;
    color: #f1f5f9;
}

[data-testid="stSidebar"] {
    background-color: #111c31;
    border-right: 1px solid #263449;
}

[data-testid="stSidebar"] * {
    color: #e2e8f0;
}

.main-title {
    font-size: 34px;
    font-weight: 800;
    color: #f8fafc;
    letter-spacing: -1px;
}

.subtitle {
    color: #94a3b8;
    font-size: 14px;
}

.metric-card {
    background: linear-gradient(145deg, #17243b, #111c31);
    border: 1px solid #263449;
    border-radius: 14px;
    padding: 25px;
    min-height: 145px;
}

.metric-label {
    color: #94a3b8;
    font-size: 14px;
    font-weight: 600;
}

.metric-value {
    color: #f8fafc;
    font-size: 36px;
    font-weight: 800;
    margin-top: 12px;
}

.metric-description {
    color: #38bdf8;
    font-size: 13px;
    margin-top: 7px;
}

.info-card {
    background-color: #17243b;
    border: 1px solid #263449;
    border-radius: 14px;
    padding: 22px;
}

div[data-testid="stForm"] {
    background-color: #111c31;
    border: 1px solid #263449;
    border-radius: 14px;
    padding: 20px;
}

.stButton button,
.stFormSubmitButton button {
    background: #2563eb;
    color: white;
    border: none;
    border-radius: 9px;
    font-weight: 600;
}

.stButton button:hover,
.stFormSubmitButton button:hover {
    background: #1d4ed8;
    color: white;
}

hr {
    border-color: #263449;
}

</style>
""", unsafe_allow_html=True)

# =====================================================
# 3. LOAD TRAINED MODEL
# =====================================================

REPO_ID = "Nusmusshakibdorlov/bank-marketing-subscription-prediction"
MODEL_FILENAME = "bank_marketing_model.joblib"


@st.cache_resource
def load_model():

    model_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=MODEL_FILENAME
    )

    return joblib.load(model_path)


try:
    model = load_model()

except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()

# =====================================================
# 4. MODEL PERFORMANCE RESULTS
# =====================================================

accuracy = 0.8488
precision = 0.3973
recall = 0.5652
f1_score = 0.4666
roc_auc = 0.8015
pr_auc = 0.4454

confusion_matrix = np.array([
    [7078, 907],
    [460, 598]
])

# =====================================================
# 5. REUSABLE METRIC CARD
# =====================================================

def metric_card(label, value, description):

    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-description">{description}</div>
    </div>
    """, unsafe_allow_html=True)

# =====================================================
# 6. SIDEBAR NAVIGATION
# =====================================================

with st.sidebar:

    st.markdown("## 🏦 BANK INTELLIGENCE")

    st.caption("MACHINE LEARNING ANALYTICS PLATFORM")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard Overview",
            "Customer Prediction",
            "Model Evaluation",
            "About Project"
        ]
    )

    st.divider()

    st.markdown("### MODEL INFORMATION")

    st.caption("Algorithm")
    st.markdown("**Tuned Random Forest**")

    st.caption("Dataset")
    st.markdown("**UCI Bank Marketing**")

    st.caption("Test Samples")
    st.markdown("**9,043 records**")

    st.divider()

    st.caption("University of Kent")
    st.caption("MSc Artificial Intelligence Portfolio")

# =====================================================
# 7. MAIN HEADER
# =====================================================

st.markdown(
    '<div class="main-title">Bank Marketing Intelligence</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Predictive Analytics | Customer Subscription Intelligence</div>',
    unsafe_allow_html=True
)

st.divider()

# =====================================================
# 8. DASHBOARD OVERVIEW
# =====================================================

if page == "Dashboard Overview":

    st.markdown("## Model Performance Overview")

    st.caption(
        "Tuned Random Forest | Held-out test dataset | 9,043 observations"
    )

    # First row of KPI cards

    c1, c2, c3 = st.columns(3, gap="large")

    with c1:
        metric_card(
            "ACCURACY",
            "84.88%",
            "Overall correct predictions"
        )

    with c2:
        metric_card(
            "PRECISION",
            "39.73%",
            "Positive prediction precision"
        )

    with c3:
        metric_card(
            "RECALL",
            "56.52%",
            "Positive cases identified"
        )

    st.write("")

    # Second row of KPI cards

    c4, c5, c6 = st.columns(3, gap="large")

    with c4:
        metric_card(
            "F1 SCORE",
            "46.66%",
            "Precision-recall balance"
        )

    with c5:
        metric_card(
            "ROC-AUC",
            "0.8015",
            "Classification discrimination"
        )

    with c6:
        metric_card(
            "PR-AUC",
            "0.4454",
            "Precision-recall performance"
        )

    st.divider()

    # =================================================
    # MODEL EVALUATION CHARTS
    # =================================================

    st.markdown("## Model Evaluation")

    left, right = st.columns(2, gap="large")

    # Confusion Matrix

    with left:

        st.markdown("### Confusion Matrix")

        fig, ax = plt.subplots(figsize=(7, 5))

        fig.patch.set_facecolor("#111c31")
        ax.set_facecolor("#111c31")

        sns.heatmap(
            confusion_matrix,
            annot=True,
            fmt=",",
            cmap="Blues",
            linewidths=2,
            linecolor="#263449",
            xticklabels=["No Subscription", "Subscription"],
            yticklabels=["No Subscription", "Subscription"],
            annot_kws={
                "size": 16,
                "weight": "bold"
            },
            cbar=False,
            ax=ax
        )

        ax.set_xlabel(
            "Predicted Class",
            color="white",
            fontsize=12
        )

        ax.set_ylabel(
            "Actual Class",
            color="white",
            fontsize=12
        )

        ax.set_title(
            "Classification Results",
            color="white",
            fontsize=15,
            pad=18
        )

        ax.tick_params(colors="white", labelsize=10)

        fig.tight_layout()

        st.pyplot(fig, use_container_width=True)

        plt.close(fig)

    # Performance Chart

    with right:

        st.markdown("### Performance Metrics")

        metrics = pd.DataFrame({
            "Metric": [
                "Accuracy",
                "Precision",
                "Recall",
                "F1 Score",
                "ROC-AUC",
                "PR-AUC"
            ],
            "Score": [
                accuracy,
                precision,
                recall,
                f1_score,
                roc_auc,
                pr_auc
            ]
        })

        fig, ax = plt.subplots(figsize=(7, 5))

        fig.patch.set_facecolor("#111c31")
        ax.set_facecolor("#111c31")

        bars = ax.barh(
            metrics["Metric"],
            metrics["Score"],
            height=0.6,
            color="#38bdf8"
        )

        ax.set_xlim(0, 1)

        ax.set_title(
            "Model Performance Comparison",
            color="white",
            fontsize=15,
            pad=18
        )

        ax.tick_params(colors="white", labelsize=10)

        for spine in ax.spines.values():
            spine.set_visible(False)

        ax.bar_label(
            bars,
            fmt="%.4f",
            padding=6,
            color="white",
            fontsize=10
        )

        ax.grid(axis="x", alpha=0.15)
        ax.set_axisbelow(True)

        fig.tight_layout()

        st.pyplot(fig, use_container_width=True)

        plt.close(fig)

    st.divider()

    # =================================================
    # CLASSIFICATION BREAKDOWN
    # =================================================

    st.markdown("## Classification Results Breakdown")

    results = pd.DataFrame({
        "Classification": [
            "True Negative",
            "False Positive",
            "False Negative",
            "True Positive"
        ],
        "Count": [
            7078,
            907,
            460,
            598
        ],
        "Interpretation": [
            "Correctly predicted No",
            "Incorrectly predicted Yes",
            "Missed subscription",
            "Correctly predicted Yes"
        ]
    })

    st.dataframe(
        results,
        hide_index=True,
        use_container_width=True
    )

    st.divider()

    # =================================================
    # KEY INSIGHTS
    # =================================================

    st.markdown("## Key Model Insights")

    a, b = st.columns(2, gap="large")

    with a:

        st.markdown("""
        <div class="info-card">
            <h4>Model Strength</h4>
            <p>
            The tuned Random Forest achieved a ROC-AUC of 0.8015,
            showing useful ability to distinguish between the
            two subscription classes.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with b:

        st.markdown("""
        <div class="info-card">
            <h4>Model Limitation</h4>
            <p>
            The positive-class precision is 39.73%.
            This highlights the importance of considering
            false positives when interpreting predictions.
            </p>
        </div>
        """, unsafe_allow_html=True)

# =====================================================
# 9. CUSTOMER PREDICTION
# =====================================================

elif page == "Customer Prediction":

    st.markdown("## Customer Subscription Prediction")

    st.caption(
        "Enter customer information to generate a model prediction."
    )

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            st.markdown("### Personal Information")

            age = st.number_input(
                "Age",
                min_value=18,
                max_value=100,
                value=35
            )

            job = st.selectbox(
                "Job",
                [
                    "admin.", "blue-collar", "entrepreneur",
                    "housemaid", "management", "retired",
                    "self-employed", "services", "student",
                    "technician", "unemployed", "unknown"
                ]
            )

            marital = st.selectbox(
                "Marital Status",
                ["married", "single", "divorced"]
            )

            education = st.selectbox(
                "Education",
                ["primary", "secondary", "tertiary", "unknown"]
            )

            balance = st.number_input(
                "Account Balance",
                value=1000
            )

            default = st.selectbox(
                "Credit in Default",
                ["no", "yes"]
            )

            housing = st.selectbox(
                "Housing Loan",
                ["yes", "no"]
            )

        with col2:

            st.markdown("### Campaign Information")

            loan = st.selectbox(
                "Personal Loan",
                ["yes", "no"]
            )

            contact = st.selectbox(
                "Contact Type",
                ["cellular", "telephone", "unknown"]
            )

            day = st.number_input(
                "Last Contact Day",
                min_value=1,
                max_value=31,
                value=15
            )

            day_of_week = st.number_input(
                "Day of Week",
                min_value=1,
                max_value=31,
                value=15
            )

            month = st.selectbox(
                "Last Contact Month",
                [
                    "jan", "feb", "mar", "apr",
                    "may", "jun", "jul", "aug",
                    "sep", "oct", "nov", "dec"
                ]
            )

            campaign = st.number_input(
                "Contacts During This Campaign",
                min_value=1,
                value=1
            )

            pdays = st.number_input(
                "Days Since Previous Contact",
                min_value=-1,
                value=-1
            )

            previous = st.number_input(
                "Previous Contacts",
                min_value=0,
                value=0
            )

            poutcome = st.selectbox(
                "Previous Campaign Outcome",
                ["unknown", "failure", "other", "success"]
            )

        submitted = st.form_submit_button(
            "Generate Prediction",
            use_container_width=True
        )

    if submitted:

        input_data = pd.DataFrame([{
            "age": age,
            "job": job,
            "marital": marital,
            "education": education,
            "default": default,
            "balance": balance,
            "housing": housing,
            "loan": loan,
            "contact": contact,
            "day": day,
            "day_of_week": day_of_week,
            "month": month,
            "campaign": campaign,
            "pdays": pdays,
            "previous": previous,
            "poutcome": poutcome
        }])

        prediction = model.predict(input_data)[0]

        probability = model.predict_proba(input_data)[0][1]

        st.divider()

        st.markdown("## Prediction Results")

        left, right = st.columns(2)

        with left:

            if prediction == "yes":

                st.success("Prediction: May Subscribe")

            else:

                st.warning("Prediction: May Not Subscribe")

        with right:

            st.metric(
                "Subscription Probability",
                f"{probability:.2%}"
            )

        st.progress(float(probability))

        st.caption(
            "The prediction is a model estimate, not a guarantee "
            "of customer behaviour."
        )

# =====================================================
# 10. MODEL EVALUATION PAGE
# =====================================================

elif page == "Model Evaluation":

    st.markdown("## Detailed Model Evaluation")

    st.caption(
        "Evaluation results from the held-out test dataset."
    )

    # Large evaluation KPI cards

    c1, c2, c3 = st.columns(3, gap="large")

    with c1:
        metric_card("ACCURACY", "84.88%", "Overall performance")

    with c2:
        metric_card("ROC-AUC", "0.8015", "Discrimination ability")

    with c3:
        metric_card("PR-AUC", "0.4454", "Precision-recall area")

    st.divider()

    # Confusion matrix

    st.markdown("### Confusion Matrix")

    fig, ax = plt.subplots(figsize=(8, 6))

    fig.patch.set_facecolor("#111c31")
    ax.set_facecolor("#111c31")

    sns.heatmap(
        confusion_matrix,
        annot=True,
        fmt=",",
        cmap="Blues",
        linewidths=2,
        linecolor="#263449",
        xticklabels=["Predicted No", "Predicted Yes"],
        yticklabels=["Actual No", "Actual Yes"],
        annot_kws={
            "size": 18,
            "weight": "bold"
        },
        cbar=False,
        ax=ax
    )

    ax.set_xlabel("Predicted Label", color="white", fontsize=13)
    ax.set_ylabel("Actual Label", color="white", fontsize=13)

    ax.set_title(
        "Tuned Random Forest Classification Results",
        color="white",
        fontsize=16,
        pad=20
    )

    ax.tick_params(colors="white", labelsize=11)

    fig.tight_layout()

    st.pyplot(fig, use_container_width=True)

    plt.close(fig)

    st.divider()

    # Performance table

    st.markdown("### Performance Metrics")

    evaluation = pd.DataFrame({
        "Metric": [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
            "ROC-AUC",
            "PR-AUC"
        ],
        "Score": [
            accuracy,
            precision,
            recall,
            f1_score,
            roc_auc,
            pr_auc
        ]
    })

    st.dataframe(
        evaluation,
        hide_index=True,
        use_container_width=True
    )

    # Performance chart

    fig, ax = plt.subplots(figsize=(9, 5))

    fig.patch.set_facecolor("#111c31")
    ax.set_facecolor("#111c31")

    bars = ax.barh(
        evaluation["Metric"],
        evaluation["Score"],
        color="#38bdf8",
        height=0.6
    )

    ax.set_xlim(0, 1)

    ax.set_title(
        "Performance Metrics Comparison",
        color="white",
        fontsize=16,
        pad=20
    )

    ax.tick_params(colors="white", labelsize=11)

    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.bar_label(
        bars,
        fmt="%.4f",
        padding=7,
        color="white",
        fontsize=11
    )

    ax.grid(axis="x", alpha=0.15)
    ax.set_axisbelow(True)

    fig.tight_layout()

    st.pyplot(fig, use_container_width=True)

    plt.close(fig)

    st.divider()

    # Classification interpretation

    st.markdown("### Classification Results Breakdown")

    st.write("""
    | Classification | Count | Meaning |
    |---|---:|---|
    | True Negative | 7,078 | Correctly predicted no subscription |
    | False Positive | 907 | Predicted subscription, but actual outcome was no |
    | False Negative | 460 | Missed an actual subscription |
    | True Positive | 598 | Correctly predicted subscription |
    """)

    st.divider()

    st.markdown("### ROC Curve")

    st.info(
        "ROC-AUC is verified at 0.8015. "
        "The full ROC curve will be displayed once the actual "
        "FPR and TPR arrays are transferred from Google Colab."
    )

# =====================================================
# 11. ABOUT PROJECT
# =====================================================

elif page == "About Project":

    st.markdown("## About This Project")

    st.write("""
    This project explores machine learning approaches for predicting
    whether bank customers will subscribe to a term deposit.

    It uses the UCI Bank Marketing dataset and compares multiple
    classification algorithms.
    """)

    st.markdown("### Technical Details")

    st.write("""
    - Dataset: UCI Bank Marketing Dataset
    - Dataset size: 45,211 observations
    - Predictors: 16
    - Selected model: Tuned Random Forest
    - Preprocessing: Imputation, scaling and one-hot encoding
    - Validation: Stratified train/test split and cross-validation
    - Evaluation: Accuracy, Precision, Recall, F1, ROC-AUC and PR-AUC
    """)

    st.markdown("### Research Considerations")

    st.write("""
    Call duration was excluded to avoid data leakage because it is
    only known after the marketing call has ended.

    The dataset has an imbalanced target distribution, so accuracy
    alone is not sufficient to evaluate model quality.
    """)

    st.markdown("### Limitations")

    st.write("""
    - Results depend on the dataset and its distribution.
    - Model probabilities are estimates and may require calibration.
    - Performance on new populations may differ.
    - The model should not be the sole basis for real-world decisions.
    """)

# =====================================================
# 12. FOOTER
# =====================================================

st.divider()

st.markdown(
    """
    <center style="color:#94a3b8; font-size:12px;">
    BANK MARKETING INTELLIGENCE
    <br>
    MSc Artificial Intelligence Portfolio Project
    <br>
    University of Kent
    </center>
    """,
    unsafe_allow_html=True
)
