
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load trained models
kmeans = joblib.load("kmeans_model.pkl")
scaler = joblib.load("scaler.pkl")

# Streamlit application
st.title("Customer Segmentation App")
st.write("Enter customer details to predict the segment")

# Customer inputs
age = st.number_input("Age", min_value=18, max_value=100, value=35)

income = st.number_input(
    "Income", min_value=0, max_value=20000, value=5000
)

total_spending = st.number_input(
    "Total Spending (sum of purchases)",
    min_value=0, max_value=5000, value=1000
)

num_web_purchase = st.number_input(
    "Number of Web Purchases",
    min_value=0, max_value=100, value=10
)

num_store_purchase = st.number_input(
    "Number of Store Purchases",
    min_value=0, max_value=100, value=10
)

num_web_visits = st.number_input(
    "Number of Web Visits",
    min_value=0, max_value=50, value=3
)

recency = st.number_input(
    "Recency (days since last purchase)",
    min_value=0, max_value=365, value=30
)

# Create input DataFrame
input_data = pd.DataFrame({
    "Age": [age],
    "Income": [income],
    "Total_spending": [total_spending],
    "NumWebPurchases": [num_web_purchase],
    "NumStorePurchases": [num_store_purchase],
    "NumWebVisitsMonth": [num_web_visits],
    "Recency": [recency]
})

# Scale input data
input_scaled = scaler.transform(input_data)

# Predict customer segment
if st.button("Predict Segment"):
    cluster = kmeans.predict(input_scaled)[0]
    st.success(f"Predicted Segment: Cluster {cluster}")
