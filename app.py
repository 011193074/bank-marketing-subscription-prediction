import streamlit as st
import pandas as pd
import joblib
from huggingface_hub import hf_hub_download

# Page configuration
st.set_page_config(
    page_title="Bank Marketing Prediction",
    page_icon="🏦",
    layout="wide"
)

# Hugging Face model repository
REPO_ID = "Nusmusshakibdorlov/bank-marketing-subscription-prediction"
MODEL_FILENAME = "bank_marketing_model.joblib"

# Load trained model
@st.cache_resource
def load_model():
    model_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=MODEL_FILENAME
    )
    return joblib.load(model_path)

model = load_model()

# Application title
st.title("🏦 Bank Marketing Subscription Prediction")

st.write(
    "Predict whether a customer is likely to subscribe "
    "to a bank term deposit using a trained machine learning model."
)

st.info(
    "Enter customer information below. The duration feature "
    "is excluded to prevent data leakage."
)

# Input form
with st.form("prediction_form"):

    st.subheader("Customer Information")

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
            ["admin.", "blue-collar", "entrepreneur", "housemaid",
             "management", "retired", "self-employed", "services",
             "student", "technician", "unemployed", "unknown"]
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
            ["jan", "feb", "mar", "apr", "may", "jun",
             "jul", "aug", "sep", "oct", "nov", "dec"]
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

    submitted = st.form_submit_button("Predict Subscription")

# Prediction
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

    st.subheader("Prediction Result")

    if prediction == "yes":
        st.success(
            "The model predicts that the customer may subscribe."
        )
    else:
        st.warning(
            "The model predicts that the customer may not subscribe."
        )

    st.metric(
        "Predicted Subscription Probability",
        f"{probability:.2%}"
    )

    st.caption(
        "This is a machine learning prediction, not a guarantee "
        "of customer behaviour."
    )
