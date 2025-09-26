import streamlit as st
import numpy as np
import pandas as pd
import joblib
import time


label_encoder = joblib.load("label_encoder.pkl")
scaler = joblib.load("scaler.pkl")
model = joblib.load("model.pkl")

st.title("Employee Performance Predictor")
# st.write("Select the values and click 'Predict Stock Index' to predict the stock index")
st.write("Select the values and click 'Performance' to predict the performance")

# input_features = [
#             st.slider('Age: ',18,60),                    
#             st.slider('Gender: ',0,1), 
#             st.slider('EducationBackground: ',0,5),
#             st.slider('MaritalStatus: ',0,3),
#             st.slider('EmpDepartment: ',0,7),
#             st.slider('EmpJobRole: ',0,10),
#             st.slider('BusinessTravelFrequency: ',0,5),
#             st.slider('DistanceFromHome: ',1,29),
#             st.slider('EmpEducationLevel: ',1,5),
#             st.slider('EmpEnvironmentSatisfaction: ',1,4),
#             st.slider('EmpHourlyRate: ',30,100),
#             st.slider('EmpJobInvolvement: ',1,4),
#             st.slider('EmpJobLevel: ',1,5),
#             st.slider('EmpJobSatisfaction: ',1,4),
#             st.slider('NumCompaniesWorked: ',0,9),
#             st.slider('OverTime: ',0,1),
#             st.slider('EmpLastSalaryHikePercent: ',11,25),
#             st.slider('EmpRelationshipSatisfaction: ',1,4),
#             st.slider('TotalWorkExperienceInYears: ',0,40),
#             st.slider('TrainingTimesLastYear: ',0,6),
#             st.slider('EmpWorkLifeBalance: ',1,4),
#             st.slider('ExperienceYearsAtThisCompany: ',0,40),
#             st.slider('ExperienceYearsInCurrentRole: ',0,18),
#             st.slider('YearsSinceLastPromotion: ',0,15),
#             st.slider('YearsWithCurrManager: ',0,17),
#             st.slider('Attrition: ',0,1),
#             ]

input_features = [
            st.slider('EmpLastSalaryHikePercent: ',11,25),
            st.slider('EmpEnvironmentSatisfaction: ',1,4),
            st.slider('YearsSinceLastPromotion: ',0,15),
            st.slider('EmpHourlyRate: ',30,100),
            st.slider('ExperienceYearsInCurrentRole: ',0,18),
            st.slider('Age: ',18,60),
            st.slider('ExperienceYearsAtThisCompany: ',0,40),
            st.slider('YearsWithCurrManager: ',0,17),
            st.slider('TotalWorkExperienceInYears: ',0,40),
            st.slider('EmpEducationLevel: ',1,5),   
            #st.selectbox('Gender: ', ['Male','Female']),                           
            st.slider('Gender: ',0,1), 
            st.slider('EducationBackground: ',0,5),
            st.slider('MaritalStatus: ',0,3),
            st.slider('EmpDepartment: ',0,7),
            st.slider('EmpJobRole: ',0,10),
            st.slider('BusinessTravelFrequency: ',0,5),
            st.slider('DistanceFromHome: ',1,29),                 
            st.slider('EmpJobInvolvement: ',1,4),
            st.slider('EmpJobLevel: ',1,5),
            st.slider('EmpJobSatisfaction: ',1,4),
            st.slider('NumCompaniesWorked: ',0,9),
            st.slider('OverTime: ',0,1),            
            st.slider('EmpRelationshipSatisfaction: ',1,4),            
            st.slider('TrainingTimesLastYear: ',0,6),
            st.slider('EmpWorkLifeBalance: ',1,4),                     
            st.slider('Attrition: ',0,1),
            ]

#Converting and reshaping
input_array = np.array(input_features).reshape(1, -1)


# Making predictions
if st.button('Predict Performance'):
    with st.spinner('Predicting...'):
        time.sleep(2)
        prediction = model.predict(input_array)
        st.write(f'Predicted Performance: {prediction[0]:.2f}')


# # Display button and make prediction
# if st.button('Predict Performance'):
#     # Show a loading animation using an animated GIF
#     with st.spinner('Predicting...'):
#         # Simulate a time-consuming task
#         time.sleep(2)
#         prediction = model.predict(input_array)
#         st.write(f'Predicted Performance: {prediction[0]:.2f}')
    
#     # After prediction, display the result with a color theme
#     output = 'High Performance' if prediction[0] == 1 else 'Low Performance'
#     if output == 'High Performance':
#         st.markdown(f"<h1 style='color:green;'>{output}</h1>", unsafe_allow_html=True)

#     else:
#         st.markdown(f"<h1 style='color:red;'>{output}</h1>", unsafe_allow_html=True)