import os
import numpy as np
import pandas as pd

BASE_DIR=os.path.dirname(os.path.dirname(__file__))
DATA_DIR=os.path.join(BASE_DIR,"data")
os.makedirs(DATA_DIR,exist_ok=True)

np.random.seed(42)
n=500

#synthetic medical features
age=np.random.randint(20,80,n)
bmi=np.random.normal(27,4,n)
systolic_bp=np.random.normal(120,15,n)
diastolic_bp=systolic_bp-np.random.normal(40,5,n)
cholesterol=np.random.normal(200,30,n)
glucose=np.random.normal(100,20,n)
smoker=np.random.binomial(1,0.3,n)
exercise_freq=np.random.randint(0,7,n)

#Linear formula+noise
risk_score=(
    0.3*age+
    2.0*(bmi-25)+
    0.4*(systolic_bp-120)+
    0.2*(cholesterol-200)+
    0.3*(glucose-100)-
    5.0*exercise_freq+
    10.0*smoker+
    np.random.normal(0,10,n)
)

df=pd.DataFrame({
    "Age":age,
    "BMI":bmi,
    "systolicBP":systolic_bp,
    "diastolicBp":diastolic_bp,
    "cholesterol":cholesterol,
    "glucose":glucose,
    "smoker":smoker,
    "exercisefreq":exercise_freq,
    "riskscore":risk_score
})
data_path=os.path.join(DATA_DIR,"medical_risk_data.csv")
df.to_csv(data_path,index=False)

print(f"Synthetic dataset created at: {data_path}")
print(df.head())


