import streamlit as st
import numpy as np
import pandas as pd
import joblib
import time


label_encoder = joblib.load("label_encoder.pkl")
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
#gender = st.sidebar.selectbox("Gender", ['Male', 'Female'])
#education = st.sidebar.selectbox("Education Background", ['Marketing', 'Medical', 'Life Sciences', 'Human Resources', 'Technical Degree', 'Other'])
#marital_status = st.sidebar.selectbox("Marital Status", ['Single', 'Married', 'Divorced'])
department = st.sidebar.selectbox("Department", ['Sales', 'Development', 'Human Resources', 'Data Science'])
job_role = st.sidebar.selectbox("Job Role", ['Sales Executive', 'Developer', 'Senior Developer', 'Manager', 'Sales Representative', 'Human Resources', 'Data Scientist'])
#travel_freq = st.sidebar.selectbox("Business Travel Frequency", ['Travel_Rarely', 'Travel_Frequently', 'Non-Travel'])
#overtime = st.sidebar.selectbox("Overtime", ['Yes', 'No'])
#attrition = st.sidebar.selectbox("Attrition", ['Yes', 'No'])

# Input fields for numerical features
st.sidebar.subheader("Numerical Features")
#age = st.sidebar.slider("Age", 18, 60, 30)
distance = st.sidebar.slider("Distance From Home", 1, 29, 10) #
#education_level = st.sidebar.slider("Education Level", 1, 5, 3)
env_satisfaction = st.sidebar.slider("Environment Satisfaction", 1, 4, 3) #
hourly_rate = st.sidebar.slider("Hourly Rate", 30, 100, 65) #
#job_involvement = st.sidebar.slider("Job Involvement", 1, 4, 3)
#job_level = st.sidebar.slider("Job Level", 1, 5, 2)
#job_satisfaction = st.sidebar.slider("Job Satisfaction", 1, 4, 3)
#num_companies = st.sidebar.slider("Number of Companies Worked", 0, 9, 1)
salary_hike = st.sidebar.slider("Last Salary Hike Percent", 11, 25, 15) #
#rel_satisfaction = st.sidebar.slider("Relationship Satisfaction", 1, 4, 3)
# total_exp = st.sidebar.slider("Total Work Experience (Years)", 0, 40, 10)
# training_times = st.sidebar.slider("Training Times Last Year", 0, 6, 2)
# work_life_balance = st.sidebar.slider("Work Life Balance", 1, 4, 3)
# exp_company = st.sidebar.slider("Experience Years At This Company", 0, 40, 5)
exp_role = st.sidebar.slider("Experience Years In Current Role", 0, 18, 3) #
years_since_prom = st.sidebar.slider("Years Since Last Promotion", 0, 15, 1) #
#years_with_manager = st.sidebar.slider("Years With Current Manager", 0, 17, 2)

# Creating a dictionary with input data
input_data = {
    #'Age': age, 
    'DistanceFromHome': distance, 
    #'EmpEducationLevel': education_level,
    'EmpEnvironmentSatisfaction': env_satisfaction, 
    'EmpHourlyRate': hourly_rate,
    #'EmpJobInvolvement': job_involvement, 'EmpJobLevel': job_level,
    #'EmpJobSatisfaction': job_satisfaction, 'NumCompaniesWorked': num_companies,
    'EmpLastSalaryHikePercent': salary_hike, 
    #'EmpRelationshipSatisfaction': rel_satisfaction,
    #'TotalWorkExperienceInYears': total_exp, 'TrainingTimesLastYear': training_times,
    #'EmpWorkLifeBalance': work_life_balance, 'ExperienceYearsAtThisCompany': exp_company,
    'ExperienceYearsInCurrentRole': exp_role, 'YearsSinceLastPromotion': years_since_prom,
    # 'YearsWithCurrManager': years_with_manager,
    # 'Gender_Male': 1 if gender == 'Male' else 0,
    # 'EducationBackground_Marketing': 1 if education == 'Marketing' else 0,
    # 'EducationBackground_Medical': 1 if education == 'Medical' else 0,
    # 'EducationBackground_Life Sciences': 1 if education == 'Life Sciences' else 0,
    # 'EducationBackground_Human Resources': 1 if education == 'Human Resources' else 0,
    # 'EducationBackground_Technical Degree': 1 if education == 'Technical Degree' else 0,
    # 'EducationBackground_Other': 1 if education == 'Other' else 0,
    # 'MaritalStatus_Married': 1 if marital_status == 'Married' else 0,
    # 'MaritalStatus_Divorced': 1 if marital_status == 'Divorced' else 0,
    'EmpDepartment_Development': 1 if department == 'Development' else 0,
    'EmpDepartment_Human Resources': 1 if department == 'Human Resources' else 0,
    'EmpDepartment_Data Science': 1 if department == 'Data Science' else 0,
    'EmpJobRole_Developer': 1 if job_role == 'Developer' else 0,
    'EmpJobRole_Senior Developer': 1 if job_role == 'Senior Developer' else 0,
    'EmpJobRole_Manager': 1 if job_role == 'Manager' else 0,
    'EmpJobRole_Sales Representative': 1 if job_role == 'Sales Representative' else 0,
    'EmpJobRole_Human Resources': 1 if job_role == 'Human Resources' else 0,
    'EmpJobRole_Data Scientist': 1 if job_role == 'Data Scientist' else 0,
    #'BusinessTravelFrequency_Travel_Frequently': 1 if travel_freq == 'Travel_Frequently' else 0,
    #'BusinessTravelFrequency_Non-Travel': 1 if travel_freq == 'Non-Travel' else 0,
    #'OverTime_Yes': 1 if overtime == 'Yes' else 0,
    #'Attrition_Yes': 1 if attrition == 'Yes' else 0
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