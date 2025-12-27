import streamlit as st
import pickle
import numpy as np

# Page config (FIRST line after imports)
st.set_page_config(page_title="Wine Predictor 🍷", layout="centered")

st.title("🍷 Wine Quality Predictor")

# Load trained model (Wine dataset model)
model = pickle.load(open("wine_model.pkl", "rb"))

st.write("Enter wine chemical properties:")

# -------- INPUTS (Wine Dataset features) --------
alcohol = st.number_input("Alcohol", 0.0, 20.0, 7.9, 0.1)
malic_acid = st.number_input("Malic Acid", 0.0, 10.0, 0.35, 0.01)
ash = st.number_input("Ash", 0.0, 10.0, 0.46, 0.01)
alcalinity = st.number_input("Alcalinity of Ash", 0.0, 50.0, 3.6, 0.1)
magnesium = st.number_input("Magnesium", 0.0, 200.0, 0.078, 0.001)
phenols = st.number_input("Total Phenols", 0.0, 50.0, 15.0, 0.1)
flavanoids = st.number_input("Flavanoids", 0.0, 50.0, 37.0, 0.1)
nonflavanoid_phenols = st.number_input(
    "Nonflavanoid Phenols", 0.0, 2.0, 0.9973, 0.0001
)
proanthocyanins = st.number_input("Proanthocyanins", 0.0, 10.0, 3.35, 0.01)
color_intensity = st.number_input("Color Intensity", 0.0, 20.0, 0.86, 0.01)
hue = st.number_input("Hue", 0.0, 15.0, 12.8, 0.1)

# -------- PREDICTION --------
if st.button("Predict Wine Class 🍷"):
    sample = np.array([[alcohol, malic_acid, ash, alcalinity,
                        magnesium, phenols, flavanoids,
                        nonflavanoid_phenols, proanthocyanins,
                        color_intensity, hue]])

    prediction = model.predict(sample)[0]

    st.success(f"🍷 Predicted Wine Class: {prediction}")
