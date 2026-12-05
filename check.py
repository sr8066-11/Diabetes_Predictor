import joblib
model = joblib.load("diabetes_logreg_pipeline.joblib")
print(model.feature_names_in_)