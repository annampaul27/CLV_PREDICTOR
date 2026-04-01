import streamlit as st
import pandas as pd

from clv_model import load_data, train_pipeline, predict_customer

st.set_page_config(page_title="CLV Predictor", layout="wide")

st.title("📊 Customer Lifetime Value (CLV) Predictor")

# -----------------------------
# FILE UPLOAD
# -----------------------------
uploaded_file = st.file_uploader("Upload your dataset (Excel file)", type=["xlsx"])

if uploaded_file:

    df = load_data(uploaded_file)
    st.success("✅ Data loaded successfully!")

    st.subheader("Preview of Data")
    st.dataframe(df.head())

    # -----------------------------
    # TRAIN MODEL
    # -----------------------------
    if st.button("🚀 Train Model"):

        with st.spinner("Training model... please wait"):
            clv_model, churn_model, scaler, feature_cols = train_pipeline(df)

        st.success("🎉 Model trained successfully!")

        # Save in session
        st.session_state["model"] = (clv_model, churn_model, scaler, feature_cols)

# -----------------------------
# PREDICTION SECTION
# -----------------------------
if "model" in st.session_state:

    st.subheader("🔮 Predict Customer CLV")

    # Inputs
    recency = st.number_input("Recency (days)", 0, 365, 30)
    frequency = st.number_input("Frequency", 0, 100, 5)
    monetary = st.number_input("Monetary Value", 0.0, 10000.0, 500.0)
    tenure = st.number_input("Tenure (days)", 0, 1000, 180)
    avg_order_value = st.number_input("Avg Order Value", 0.0, 1000.0, 100.0)
    std_order_value = st.number_input("Std Order Value", 0.0, 500.0, 25.0)
    total_quantity = st.number_input("Total Quantity", 0, 1000, 50)
    avg_quantity = st.number_input("Avg Quantity", 0.0, 100.0, 10.0)
    unique_products = st.number_input("Unique Products", 0, 100, 15)
    preferred_day = st.number_input("Preferred Day (0=Mon)", 0, 6, 2)
    preferred_hour = st.number_input("Preferred Hour", 0, 23, 14)
    avg_days_between_orders = st.number_input("Avg Days Between Orders", 0.0, 365.0, 30.0)

    if st.button("Predict CLV"):

        clv_model, churn_model, scaler, feature_cols = st.session_state["model"]

        customer_data = {
            'recency': recency,
            'frequency': frequency,
            'monetary': monetary,
            'tenure': tenure,
            'avg_order_value': avg_order_value,
            'std_order_value': std_order_value,
            'total_quantity': total_quantity,
            'avg_quantity': avg_quantity,
            'unique_products': unique_products,
            'preferred_day': preferred_day,
            'preferred_hour': preferred_hour,
            'avg_days_between_orders': avg_days_between_orders
        }

        result = predict_customer(
            customer_data,
            clv_model,
            churn_model,
            scaler,
            feature_cols
        )

        st.subheader("📈 Prediction Result")
        st.write(f"💰 Predicted CLV: {result['predicted_clv']}")
        st.write(f"⚠️ Churn Probability: {result['churn_probability']}")
        st.write(f"🚨 Risk Level: {result['churn_risk']}")