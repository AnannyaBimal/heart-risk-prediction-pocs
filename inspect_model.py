
import joblib
import json
from pathlib import Path
from xgboost import XGBClassifier

# Path to existing model artifacts
ART = Path("artifacts")

# Load the preprocessor
preprocessor = joblib.load(ART / "preprocessor.joblib")

# Load the XGBoost model
model = XGBClassifier()
model.load_model(str(ART / "xgboost_model.json"))

print("\n========== PREPROCESSOR FEATURES ==========")

try:
    features = preprocessor.get_feature_names_out()

    for i, feature in enumerate(features, start=1):
        print(i, feature)

    print("\nTotal processed features:", len(features))

except Exception as e:
    print("Could not retrieve feature names:", e)

print("\n========== XGBOOST MODEL ==========")
print("Number of model features:", model.get_booster().num_features())
print("Model feature names:", model.get_booster().feature_names)

print("\n========== MODEL PARAMETERS ==========")
print(model.get_params())

print("\n========== METRICS ==========")

with open(ART / "metrics.json", "r") as f:
    metrics = json.load(f)

print(json.dumps(metrics, indent=4))

print("\n========== ORIGINAL INPUT FEATURES ==========")

print("Features expected before preprocessing:")

try:
    for i, feature in enumerate(preprocessor.feature_names_in_, start=1):
        print(i, feature)
except AttributeError:
    print("Original feature names are unavailable.")

print("\n========== TRANSFORMER DETAILS ==========")

for name, transformer, columns in preprocessor.transformers_:
    print(f"\nTransformer: {name}")
    print("Columns:", columns)