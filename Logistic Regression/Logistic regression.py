
# Task 6: Streamlit Deployment Template

# Save model
import joblib

# streamlit_app.py template

import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load("titanic_logistic_model.pkl")

st.title("Titanic Survival Prediction App")

# User inputs
pclass = st.selectbox("Pclass", [1,2,3])
sex = st.selectbox("Sex", ["male","female"])
age = st.slider("Age", 0, 80, 25)
sibsp = st.number_input("SibSp", 0, 8, 0)
parch = st.number_input("Parch", 0, 6, 0)
fare = st.number_input("Fare", 0.0, 600.0, 32.0)
embarked = st.selectbox("Embarked", ["C","Q","S"])

# Encode categorical
sex_map = {"male":0, "female":1}
embarked_map = {"C":0, "Q":1, "S":2}

input_data = pd.DataFrame({
    'Pclass':[pclass],
    'Sex':[sex_map[sex]],
    'Age':[age],
    'SibSp':[sibsp],
    'Parch':[parch],
    'Fare':[fare],
    'Embarked':[embarked_map[embarked]]
})

if st.button("Predict"):
    pred = model.predict(input_data)[0]
    if pred == 1:
        st.success("Survived")
    else:
        st.error("Did not survive")
 