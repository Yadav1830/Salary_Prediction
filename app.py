import streamlit as st
import pandas as pd
import joblib

# Page Configuration
st.set_page_config(
    page_title="Salary Prediction App",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>

/* Main application background */
.stApp {
    background-color: #0B1120;
    color: #E2E8F0;
}

/* Main content spacing */
.block-container {
    padding-top: 4rem;
    padding-bottom: 2rem;
}

/* Heading styling */
h1, h2, h3 {
    color: #F8FAFC !important;
}

/* Input labels */
label {
    color: #CBD5E1 !important;
}

/* Input fields */
div[data-baseweb="input"] input {
    background-color: #1E293B;
    color: white;
}

/* Dropdown styling */
div[data-baseweb="select"] > div {
    background-color: #1E293B;
    color: white;
}

/* Button styling */
.stButton > button {
    background-color: #06B6D4;
    color: #0B1120;
    border: none;
    border-radius: 10px;
    font-weight: bold;
    height: 45px;
    width: 100%;
}

/* Button hover effect */
.stButton > button:hover {
    background-color: #22D3EE;
    color: #0B1120;
}

</style>
""", unsafe_allow_html=True)

# Page Heading
# Custom Header

st.markdown("""
<div style="background: linear-gradient(135deg, #172554, #164E63); padding: 10px 20px; min-height: 110px; border-radius: 18px; border: 1px solid #155E75; margin-bottom: 25px; text-align: center;">
<h1 style="color: #F8FAFC; font-size: 42px; margin-bottom: 12px;">💰 Employee Salary Prediction</h1>
<p style="color: #BAE6FD; font-size: 21px; margin-bottom: 8px;">Predict employee salaries using Machine Learning.</p>

</div>
""", unsafe_allow_html=True)
st.divider()

# Load saved ML objects
ridge_model = joblib.load('model/ridge_model.pkl')
encoder = joblib.load('model/encoder.pkl')
scaler = joblib.load('model/scaler.pkl')
job_titles = joblib.load('model/job_titles.pkl')

# Load Dataset
df = pd.read_csv('dataset/Salary Data.csv')

# Project Overview

st.markdown("## 📊 Project Overview")

col1, col2 = st.columns(2)

with col1:
    st.markdown("""
    <div style="
        background: #172033;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #334155;
        text-align: center;
    ">
        <p style="color: #94A3B8; font-size: 20px;">
            📁 Total Dataset Records
        </p>
        <h2 style="color: #67E8F9; font-size: 32px;">
            324
        </h2>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div style="
        background: #172033;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #334155;
        text-align: center;
    ">
        <p style="color: #94A3B8; font-size: 20px;">
            🎯 Model R² Score
        </p>
        <h2 style="color: #67E8F9; font-size: 32px;">
            87.13%
        </h2>
    </div>
    """, unsafe_allow_html=True)

st.write("")


# Dataset Preview

with st.expander("View Dataset Preview"):
    st.dataframe(
        df.head(10),
        use_container_width=True,
        height=220
    )

# Employee Details
# Employee Input Section

st.markdown("""
<div style="
    background-color: #172033;
    padding: 20px;
    border-radius: 15px;
    border: 1px solid #334155;
    margin-bottom: 20px;
">
    <h3 style="color: #67E8F9;">👤 Employee Information</h3>
    <p style="color: #94A3B8;">
        Please provide the employee details below.
    </p>
</div>
""", unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    age = st.number_input(
        "Age",
        min_value=18,
        max_value=65,
        value=30
    )

    education = st.selectbox(
        "Education Level",
        ["Bachelor's", "Master's", "PhD"]
    )

with col2:
    experience = st.number_input(
        "Years of Experience",
        min_value=0,
        max_value=45,
        value=4
    )

    job_title = st.selectbox(
        "Job Title",
        job_titles
    )

st.divider()

if st.button("Predict Salary"):

    new_employee = pd.DataFrame({
        'Age': [age],
        'Education Level': [education],
        'Job Title': [job_title],
        'Years of Experience': [experience]
    })

    # Encode categorical columns
    new_employee[['Education Level', 'Job Title']] = encoder.transform(
        new_employee[['Education Level', 'Job Title']]
    )

    # Scale the input data
    new_employee_scaled = scaler.transform(new_employee)

    # Predict salary using Ridge Regression
    prediction = ridge_model.predict(new_employee_scaled)

    # Display predicted salary
    st.success(f"Predicted Annual Salary: ₹{prediction[0]:,.2f}")

    