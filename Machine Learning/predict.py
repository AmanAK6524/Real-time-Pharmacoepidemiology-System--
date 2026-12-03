
import joblib
import pandas as pd

# Load trained model
model = joblib.load("models/adr_model.pkl")

def predict_adr(patient_data):

    # Convert input into DataFrame
    patient_df = pd.DataFrame([patient_data])

    # Predict signal
    prediction = model.predict(patient_df)[0]

    # Get model probability
    probability = model.predict_proba(patient_df)[0][1]

    result = {
        "potential_adr_signal": int(prediction),
        "model_score": round(float(probability), 4)
    }

    return result


# Test prediction
if __name__ == "__main__":

    patient = {
        "age": 55,
        "condition": "Diabetes",
        "medication_class": "Antidiabetic",
        "medication_count": 2,
        "days_on_medication": 120,
        "missed_doses": 1,
        "symptom_score": 5,
        "lab_change_score": 3.5,
        "previous_adr": 0
    }

    result = predict_adr(patient)

    print("\nPrediction Result:")
    print(result)
