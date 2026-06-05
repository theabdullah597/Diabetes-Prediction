import joblib
import numpy as np

# Load saved model and scaler
model = joblib.load("best_model.joblib")
scaler = joblib.load("scaler.joblib")

print("Enter patient details:")

pregnancies = float(input("Pregnancies: "))
glucose = float(input("Glucose: "))
blood_pressure = float(input("BloodPressure: "))
skin_thickness = float(input("SkinThickness: "))
insulin = float(input("Insulin: "))
bmi = float(input("BMI: "))
dpf = float(input("DiabetesPedigreeFunction: "))
age = float(input("Age: "))

# Same feature order as training
sample = np.array([[pregnancies, glucose, blood_pressure, skin_thickness,
                    insulin, bmi, dpf, age]])

# Scale and predict
sample_scaled = scaler.transform(sample)
pred = model.predict(sample_scaled)[0]

# Optional probability (if model supports it)
if hasattr(model, "predict_proba"):
    prob = model.predict_proba(sample_scaled)[0][1]  # probability of class 1
    print(f"\nDiabetes probability: {prob*100:.2f}%")

if pred == 1:
    print("Prediction: Diabetic (1)")
else:
    print("Prediction: Non-diabetic (0)")