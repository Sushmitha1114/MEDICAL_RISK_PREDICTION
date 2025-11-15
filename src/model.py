import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error,r2_score
import joblib

BASE_DIR=os.path.dirname(os.path.dirname(__file__))
DATA_PATH=os.path.join(BASE_DIR,"data","medical_risk_data.csv")
OUTPUT_DIR=os.path.join(BASE_DIR,"outputs")
MODEL_DIR=os.path.join(OUTPUT_DIR,"models")
FIG_DIR=os.path.join(OUTPUT_DIR,"figures")

os.makedirs(MODEL_DIR,exist_ok=True)
os.makedirs(FIG_DIR,exist_ok=True)

df=pd.read_csv(DATA_PATH)
X=df.drop(columns=["riskscore"])
y=df["riskscore"]

X_train,X_test,y_train,y_test=train_test_split(
    X,y,test_size=0.2,random_state=42
)

pipeline=Pipeline([
    ("scaler",StandardScaler()),
    ("model",LinearRegression())
])
pipeline.fit(X_train,y_train)
y_pred=pipeline.predict(X_test)

mse=mean_squared_error(y_test,y_pred)
r2=r2_score(y_test,y_pred)
print(f"\nTest MSE:{mse:2f}")
print(f"Test R square:{r2:3f}")


coef=pipeline.named_steps["model"].coef_
features=X.columns
coeff_df=pd.DataFrame({"Feature":features,"Coefficient":coef})
coeff_df=coeff_df.sort_values(by="Coefficient",key=abs,ascending=False)
print("\nFeature Coefficients:\n",coeff_df)

coeff_df.to_csv(os.path.join(FIG_DIR,"coefficients.csv"),index=False)
residuals=y_test-y_pred
plt.scatter(y_pred,residuals)
plt.axhline(0,color="black",linestyle="--")
plt.xlabel("Predicted")
plt.ylabel("Residuals")
plt.title("Residuals vs Predicted (Test Set)")
plt.savefig(os.path.join(FIG_DIR,"residuals_vs_predicted.png"))
plt.close()


model_path=os.path.join(MODEL_DIR,"linear_regression_model.pkl")
joblib.dump(pipeline,model_path)

print(f"\n Model saved to: {model_path}")
print(f"Results saved in: {FIG_DIR}")



