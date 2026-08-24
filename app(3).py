import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Employee Attrition Prediction", page_icon="📊", layout="centered")

@st.cache_resource
def load_model():
    return joblib.load("employee_attrition_model.pkl")

model = load_model()

st.title("📊 Employee Attrition Prediction")
st.write("Predict whether an employee is likely to leave the company using a Decision Tree model.")

department = st.selectbox("Department", ['Engineering', 'Finance', 'HR', 'IT', 'Marketing', 'Operations', 'Sales'])
age = st.slider("Age", 18, 60, 30)
job_level = st.selectbox("Job Level", [1,2,3,4,5])
years = st.slider("Years at Company", 0, 40, 5)
income = st.number_input("Monthly Income", 1000, 50000, 10000)
job_sat = st.slider("Job Satisfaction", 1, 4, 3)
wlb = st.slider("Work-Life Balance", 1, 4, 3)
overtime = st.selectbox("OverTime", ['No', 'Yes'])
distance = st.slider("Distance From Home", 1, 50, 10)
promotion = st.selectbox("Promotion in Last 5 Years", [0,1])
performance = st.selectbox("Performance Rating", [1,2,3,4])
training = st.slider("Training Hours Last Year", 0, 100, 20)

dept_map = {v:i for i,v in enumerate(['Engineering', 'Finance', 'HR', 'IT', 'Marketing', 'Operations', 'Sales'])}
ot_map = {v:i for i,v in enumerate(['No', 'Yes'])}

input_df = pd.DataFrame([{
    "Age": age,
    "Department": dept_map[department],
    "JobLevel": job_level,
    "YearsAtCompany": years,
    "MonthlyIncome": income,
    "JobSatisfaction": job_sat,
    "WorkLifeBalance": wlb,
    "OverTime": ot_map[overtime],
    "DistanceFromHome": distance,
    "PromotionLast5Years": promotion,
    "PerformanceRating": performance,
    "TrainingHoursLastYear": training
}])

if st.button("Predict Attrition"):
    pred = model.predict(input_df)[0]
    if str(pred).lower() in ["yes","1","true"]:
        st.error("⚠️ Employee is likely to leave.")
    else:
        st.success("✅ Employee is likely to stay.")

st.markdown("---")
st.caption("Developed by Harshada Adgade")
