
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from huggingface_hub import hf_hub_download

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Bank Marketing AI Dashboard",
    page_icon="🏦",
    layout="wide"
)

# ==========================================
# 2. LOAD TRAINED MODEL
# ==========================================

REPO_ID = "Nusmusshakibdorlov/bank-marketing-subscription-prediction"
MODEL_FILENAME = "bank_marketing_model.joblib"


@st.cache_resource
def load_model():
    model_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=MODEL_FILENAME
    )
    return joblib.load(model_path)


model = load_model()

# ==========================================
# 3. DASHBOARD STYLING
# ==========================================

st.markdown("""
<style>
.main-title {
    font-size: 36px;
    font-weight: 700;
}
.subtitle {
    color: #8b949e;
    font-size: 16px;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# 4. DASHBOARD HEADER
# ==========================================

st.markdown(
    '<p class="main-title">🏦 Bank Marketing AI Dashboard</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">Machine Learning | Customer Subscription Prediction</p>',
    unsafe_allow_html=True
)

st.divider()

# ==========================================
# 5. PROJECT OVERVIEW
# ==========================================

st.subheader("Project Overview")

st.write(
    "An interactive machine learning application using a tuned "
    "Random Forest model to predict whether a customer may subscribe "
    "to a bank term deposit."
)

st.info(
    "The model excludes call duration to prevent data leakage. "
    "Predictions are estimates and should not be used as the sole "
    "basis for customer decisions."
)

# ==========================================
# 6. MODEL PERFORMANCE
# ==========================================

st.subheader("Model Performance")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Accuracy", "84.88%")
col2.metric("Precision", "39.73%")
col3.metric("Recall", "56.52%")
col4.metric("ROC-AUC", "0.8015")

st.caption(
    "Performance results from the held-out test dataset."
)

st.divider()

# ==========================================
# 7. DASHBOARD TABS
# ==========================================

tab1, tab2 = st.tabs([
    "Customer Prediction",
    "Model Evaluation"
])

# ==========================================
# 8. CUSTOMER PREDICTION
# ==========================================

with tab1:

    st.subheader("Customer Information")

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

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

            default = st.selectbox(
                "Credit in Default",
                ["no", "yes"]
            )

            balance = st.number_input(
                "Account Balance",
                value=1000
            )

            housing = st.selectbox(
                "Housing Loan",
                ["yes", "no"]
            )

        with col2:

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
                "Days Since Previous Contact (-1 if never contacted)",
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
            "Predict Subscription",
            use_container_width=True
        )

    # Prediction result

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
        st.subheader("Prediction Result")

        col1, col2 = st.columns(2)

        with col1:

            if prediction == "yes":
                st.success("Predicted: May Subscribe")
            else:
                st.warning("Predicted: May Not Subscribe")

        with col2:

            st.metric(
                "Subscription Probability",
                f"{probability:.2%}"
            )

        st.progress(float(probability))

        st.caption(
            "This probability is a model estimate, not a guarantee "
            "of customer behaviour."
        )

# ==========================================
# 9. MODEL EVALUATION
# ==========================================

with tab2:

    st.subheader("Test Dataset Performance")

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
            0.8488,
            0.3973,
            0.5652,
            0.4666,
            0.8015,
            0.4454
        ]
    })

    st.dataframe(
        metrics,
        hide_index=True,
        use_container_width=True
    )

    # ======================================
    # CONFUSION MATRIX
    # ======================================

    st.subheader("Confusion Matrix")

    confusion_matrix = np.array([
        [7078, 907],
        [460, 598]
    ])

    fig, ax = plt.subplots(figsize=(4, 3))

    sns.heatmap(
        confusion_matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Predicted No", "Predicted Yes"],
        yticklabels=["Actual No", "Actual Yes"],
        ax=ax
    )

    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")
    ax.set_title("Tuned Random Forest Confusion Matrix")

    fig.tight_layout()

    st.pyplot(
        fig,
        use_container_width=False
    )

    plt.close(fig)

    # ======================================
    # PERFORMANCE GRAPH
    # ======================================

    st.subheader("Performance Metrics")

    fig, ax = plt.subplots(figsize=(6, 3))

    sns.barplot(
        data=metrics,
        x="Metric",
        y="Score",
        ax=ax
    )

    ax.set_ylim(0, 1)
    ax.set_ylabel("Score", fontsize=9)
    ax.set_xlabel("")

    ax.set_title(
        "Tuned Random Forest Performance",
        fontsize=11
    )

    ax.tick_params(
        axis="x",
        labelrotation=25,
        labelsize=8
    )

    ax.tick_params(
        axis="y",
        labelsize=8
    )

    fig.tight_layout()

    st.pyplot(
        fig,
        use_container_width=False
    )

    plt.close(fig)

    st.info(
        "The Random Forest model achieved a ROC-AUC of 0.8015 "
        "and PR-AUC of 0.4454 on the held-out test dataset."
    )

# ==========================================
# 10. FOOTER
# ==========================================

st.divider()

st.caption(
    "Bank Marketing Subscription Prediction | "
    "University of Kent MSc Artificial Intelligence Portfolio Project"
)
