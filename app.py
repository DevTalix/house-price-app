import streamlit as st
import numpy as np
import joblib
import os

# Load model if exists
MODEL_FILE = "house_price_model.pkl"

# Train a simple model if not available
if not os.path.exists(MODEL_FILE):
    from sklearn.linear_model import LinearRegression

    # Dummy training data (size in sq ft vs price)
    X = np.array([[1000], [1500], [2000], [2500], [3000]])
    y = np.array([200000, 250000, 300000, 350000, 400000])

    model = LinearRegression()
    model.fit(X, y)

    joblib.dump(model, MODEL_FILE)
else:
    model = joblib.load(MODEL_FILE)

# Streamlit UI
st.set_page_config(page_title="House Price Predictor", layout="centered")

st.title("🏡 Tendo's Price Prediction App")
st.write("Enter house details below to estimate its price.")

# Input field
size = st.number_input("Enter house size (in square feet):", min_value=500, max_value=10000, step=100)

# Prediction button
if st.button("Predict Price"):
    prediction = model.predict(np.array([[size]]))
    st.success(f"Estimated House Price: **UGX{prediction[0]:,.2f}**")
