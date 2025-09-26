import streamlit as st
import numpy as np
import pandas as pd
import joblib
import time


#label_encoder = joblib.load("label_encoder.pkl")
#scaler = joblib.load("scaler.pkl")
model = joblib.load("rf_model.pkl")

# Title of the app
st.title("Employee Performance Predictor for INX Future Inc")


st.write("Select the values and click 'Performance' to predict employee performance")

# Sidebar for input features
st.sidebar.header("Enter Employee Details")

# Defining categorical and numerical features
categorical_features = ['Gender', 'EducationBackground', 'MaritalStatus', 'EmpDepartment', 
                       'EmpJobRole', 'BusinessTravelFrequency', 'OverTime', 'Attrition']
numerical_features = ['Age', 'DistanceFromHome', 'EmpEducationLevel', 'EmpEnvironmentSatisfaction', 
                      'EmpHourlyRate', 'EmpJobInvolvement', 'EmpJobLevel', 'EmpJobSatisfaction', 
                      'NumCompaniesWorked', 'EmpLastSalaryHikePercent', 'EmpRelationshipSatisfaction', 
                      'TotalWorkExperienceInYears', 'TrainingTimesLastYear', 'EmpWorkLifeBalance', 
                      'ExperienceYearsAtThisCompany', 'ExperienceYearsInCurrentRole', 
                      'YearsSinceLastPromotion', 'YearsWithCurrManager']

# Input fields for categorical features
st.sidebar.subheader("Categorical Features")
department = st.sidebar.selectbox("Department", ['Sales', 'Development', 'Human Resources', 'Data Science'])
job_role = st.sidebar.selectbox("Job Role", ['Sales Executive', 'Developer', 'Senior Developer', 'Manager', 'Sales Representative', 'Human Resources', 'Data Scientist'])

# Input fields for numerical features
st.sidebar.subheader("Numerical Features")
distance = st.sidebar.slider("Distance From Home", 1, 29, 10) #
env_satisfaction = st.sidebar.slider("Environment Satisfaction", 1, 4, 3) #
hourly_rate = st.sidebar.slider("Hourly Rate", 30, 100, 65) #
salary_hike = st.sidebar.slider("Last Salary Hike Percent", 11, 25, 15) #
exp_role = st.sidebar.slider("Experience Years In Current Role", 0, 18, 3) #
years_since_prom = st.sidebar.slider("Years Since Last Promotion", 0, 15, 1) #

# Creating a dictionary with input data
input_data = {
    'DistanceFromHome': distance,
    'EmpEnvironmentSatisfaction': env_satisfaction, 
    'EmpHourlyRate': hourly_rate,
    'EmpLastSalaryHikePercent': salary_hike, 
    'ExperienceYearsInCurrentRole': exp_role, 'YearsSinceLastPromotion': years_since_prom,
    'EmpDepartment_Development': 1 if department == 'Development' else 0,
    'EmpDepartment_Human Resources': 1 if department == 'Human Resources' else 0,
    'EmpDepartment_Data Science': 1 if department == 'Data Science' else 0,
    'EmpJobRole_Developer': 1 if job_role == 'Developer' else 0,
    'EmpJobRole_Senior Developer': 1 if job_role == 'Senior Developer' else 0,
    'EmpJobRole_Manager': 1 if job_role == 'Manager' else 0,
    'EmpJobRole_Sales Representative': 1 if job_role == 'Sales Representative' else 0,
    'EmpJobRole_Human Resources': 1 if job_role == 'Human Resources' else 0,
    'EmpJobRole_Data Scientist': 1 if job_role == 'Data Scientist' else 0,
   }

# Converting to DataFrame
input_df = pd.DataFrame([input_data])

# Making sure all columns from training are present (adding missing columns with 0)
expected_cols = model.feature_names_in_
for col in expected_cols:
    if col not in input_df.columns:
        input_df[col] = 0

# Reordering columns to match training data
input_df = input_df[expected_cols]

# Predicting performance
if st.button('Performance'):
    with st.spinner('Predicting...'):
        time.sleep(2)
        prediction = model.predict(input_df)
        prediction_proba = model.predict_proba(input_df)
        st.write(f'Predicted Performance Rating: **{prediction[0]}**')