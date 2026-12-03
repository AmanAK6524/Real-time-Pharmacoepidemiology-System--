
import pandas as pd
import numpy as np
import os

np.random.seed(42)

n = 1000

conditions = ["Hypertension", "Diabetes", "Both"]
medications = [
    "Antihypertensive",
    "Antidiabetic",
    "Combination",
    "Other"
]

data = {
    "patient_id": range(1, n + 1),
    "age": np.random.randint(18, 85, n),
    "condition": np.random.choice(conditions, n),
    "medication_class": np.random.choice(medications, n),
    "medication_count": np.random.randint(1, 6, n),
    "days_on_medication": np.random.randint(1, 365, n),
    "missed_doses": np.random.randint(0, 10, n),
    "symptom_score": np.random.randint(0, 11, n),
    "lab_change_score": np.random.uniform(0, 10, n).round(2),
    "previous_adr": np.random.randint(0, 2, n)
}

df = pd.DataFrame(data)

# Create a simulated target label for demonstration only.
risk_score = (
    0.10 * df["medication_count"]
    + 0.12 * df["symptom_score"]
    + 0.10 * df["lab_change_score"]
    + 0.25 * df["previous_adr"]
    + 0.08 * (df["age"] >= 65).astype(int)
)

probability = 1 / (1 + np.exp(-(risk_score - 2.1)))

df["potential_adr_signal"] = (
    np.random.random(n) < probability
).astype(int)

os.makedirs("dataset", exist_ok=True)

df.to_csv("dataset/patient_data.csv", index=False)

print("Dataset created successfully!")
print(df.head())
print("\nDataset shape:", df.shape)
print("\nTarget distribution:")
print(df["potential_adr_signal"].value_counts())
