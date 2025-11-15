import os
import pandas as pd
import joblib

BASE_DIR=os.path.dirname(os.path.dirname(__file__))
MODEL_PATH=os.path.join(BASE_DIR,"outputs","models","linear_regression_model.pkl")

model=joblib.load(MODEL_PATH)

new_patient={
    "Age":55,
    "BMI":29.4,
    "systolicBP":135,
    "diastolicBp":85,
    "cholesterol":210,
    "glucose":110,
    "smoker":1,
    "exercisefreq":2
    }

df_new=pd.DataFrame([new_patient])

Predicted_risk=model.predict(df_new)
#rint()
print(f"Predicted medical risk score: {Predicted_risk[0]:.2f}")
