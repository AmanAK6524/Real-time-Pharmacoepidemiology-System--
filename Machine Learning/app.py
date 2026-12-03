
from flask import Flask, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

model = joblib.load("ML/models/adr_model.pkl")

@app.route("/predict-adr", methods=["POST"])
def predict_adr():

    try:
        data = request.get_json()

        required_features = [
            "age",
            "condition",
            "medication_class",
            "medication_count",
            "days_on_medication",
            "missed_doses",
            "symptom_score",
            "lab_change_score",
            "previous_adr"
        ]

        if not isinstance(data, dict):
            return jsonify({"error": "Invalid JSON input"}), 400

        missing = [
            key for key in required_features
            if key not in data
        ]

        if missing:
            return jsonify({
                "error": "Missing required fields",
                "fields": missing
            }), 400

        patient = pd.DataFrame([{
            key: data[key] for key in required_features
        }])

        prediction = int(model.predict(patient)[0])

        probability = float(
            model.predict_proba(patient)[0][1]
        )

        return jsonify({
            "prediction": prediction,
            "model_score": round(probability, 4),
            "message": (
                "Simulated ADR signal detected"
                if prediction == 1
                else "No simulated ADR signal detected"
            ),
            "clinical_review_required": True
        })

    except (ValueError, TypeError):
        return jsonify({"error": "Invalid input values"}), 400

    except Exception:
        app.logger.exception("Prediction failed")
        return jsonify({"error": "Prediction service error"}), 500


if __name__ == "__main__":
    app.run(debug=True)
