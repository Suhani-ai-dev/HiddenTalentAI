import streamlit as st
import pickle
import numpy as np
from pyngrok import ngrok
 
# Load trained model
model = pickle.load(open("talented_model.pkl", "rb"))
 
st.title("Hidden Talent Detector AI")
st.write("Enter student learning behavior data:")
 
# Input fields (all 6 features)
problem_solving_time = st.number_input("Problem Solving Time")
retry_count = st.number_input("Retry Count")
error_rate = st.number_input("Error Rate")
daily_study_hours = st.number_input("Daily Study Hours")
improvement_rate = st.number_input("Improvement Rate")
task_switch_frequency = st.number_input("Task Switch Frequency")
 
# Predict button
if st.button("Predict Talent"):
    features = np.array([[problem_solving_time, retry_count, error_rate,
                          daily_study_hours, improvement_rate, task_switch_frequency]])
    prediction = model.predict(features)
    st.success(f"Predicted Talent Cluster: {prediction[0]}")
 
# Ngrok public URL for live access
public_url = ngrok.connect(addr="8501")
print("Your app is live at:", public_url.public_url)
 
 
 