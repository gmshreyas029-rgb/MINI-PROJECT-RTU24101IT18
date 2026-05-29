import streamlit as st
import joblib
import numpy as np

# Load model
model = joblib.load("house_price_model.pkl")

st.set_page_config(page_title="House Price Predictor", layout="centered")

st.title("🏠 California House Price Prediction")
st.write("Enter housing details below:")

# Inputs
longitude = st.number_input("Longitude", value=-122.23)
latitude = st.number_input("Latitude", value=37.88)
housing_median_age = st.number_input("Housing Median Age", min_value=0)
total_rooms = st.number_input("Total Rooms", min_value=0)
total_bedrooms = st.number_input("Total Bedrooms", min_value=0)
population = st.number_input("Population", min_value=0)
households = st.number_input("Households", min_value=0)
median_income = st.number_input("Median Income", min_value=0.0)

# Prediction
if st.button("Predict House Price"):

    # Check if any important field is 0
    if (
        housing_median_age == 0 or
        total_rooms == 0 or
        total_bedrooms == 0 or
        population == 0 or
        households == 0 or
        median_income == 0
    ):
        st.error("⚠ Please enter valid values greater than 0 in all fields.")

    else:
        features = np.array([[ 
            longitude,
            latitude,
            housing_median_age,
            total_rooms,
            total_bedrooms,
            population,
            households,
            median_income
        ]])

        prediction = model.predict(features)

        st.success(f"🏡 Predicted House Price: ${prediction[0]:,.2f}")
