
import json, joblib, numpy as np, pandas as pd
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity
from xgboost import XGBClassifier
import shap

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"

pre = joblib.load(ART / "preprocessor.joblib")
model = XGBClassifier()
model.load_model(str(ART / "xgboost_model.json"))
rag = joblib.load(ART / "rag_index.joblib")

patient = {
    "Age": 55, "Sex": "Male", "Cholesterol": 220, "Blood Pressure": "140/90",
    "Heart Rate": 75, "Diabetes": 1, "Family History": 1, "Smoking": 1,
    "Obesity": 1, "Alcohol Consumption": 0, "Exercise Hours Per Week": 3.0,
    "Diet": "Average", "Previous Heart Problems": 1, "Medication Use": 1,
    "Stress Level": 6, "Sedentary Hours Per Day": 7.0, "Income": 150000,
    "BMI": 29.0, "Triglycerides": 250, "Physical Activity Days Per Week": 3,
    "Sleep Hours Per Day": 6, "Country": "India", "Continent": "Asia",
    "Hemisphere": "Northern Hemisphere"
}
s,d = map(int, patient["Blood Pressure"].split("/"))
patient["Systolic_BP"]=s; patient["Diastolic_BP"]=d
patient["Pulse_Pressure"]=s-d
patient["Exercise_per_Sedentary_Hour"]=patient["Exercise Hours Per Week"]/(patient["Sedentary Hours Per Day"]*7+1e-6)
patient["Activity_Sleep_Ratio"]=patient["Physical Activity Days Per Week"]/(patient["Sleep Hours Per Day"]+1e-6)
patient.pop("Blood Pressure")
raw=pd.DataFrame([patient])
xp=pre.transform(raw)
risk=float(model.predict_proba(xp)[0,1])
explainer=shap.TreeExplainer(model)
sv=np.asarray(explainer.shap_values(xp)).reshape(-1)
names=pre.get_feature_names_out()
top=sorted(zip(names,sv),key=lambda z:abs(z[1]),reverse=True)[:5]

q=" ".join(map(str,patient.values()))
qv=rag["vectorizer"].transform([q])
scores=cosine_similarity(qv,rag["matrix"]).ravel()
idx=np.argsort(scores)[::-1][:3]

print(f"Risk score: {risk*100:.2f}%")
print("Top SHAP factors:")
for n,v in top: print(f"  {n}: {v:+.4f}")
print("\nRAG evidence:")
for i in idx: print(f"  {rag['documents'][i]['topic']}: {rag['documents'][i]['text']}")
print("\nNOTE: Demo only; the supplied target is Heart Attack Risk, not time-to-recurrence.")
