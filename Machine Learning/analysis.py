
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("dataset/patient_data.csv")

# 1. Target distribution
sns.countplot(
    data=df,
    x="potential_adr_signal"
)
plt.title("Simulated ADR Signal Distribution")
plt.xlabel("Signal (0 = No, 1 = Yes)")
plt.ylabel("Number of Records")
plt.savefig("target_distribution.png")
plt.show()

# 2. Medication count analysis
sns.boxplot(
    data=df,
    x="potential_adr_signal",
    y="medication_count"
)
plt.title("Medication Count vs Simulated ADR Signal")
plt.savefig("medication_analysis.png")
plt.show()

# 3. Condition distribution
sns.countplot(
    data=df,
    x="condition",
    hue="potential_adr_signal"
)
plt.title("Condition-wise Simulated Signal Distribution")
plt.savefig("condition_analysis.png")
plt.show()

# 4. Correlation heatmap
numeric_df = df.select_dtypes(include="number")

plt.figure(figsize=(10, 7))
sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("correlation_heatmap.png")
plt.show()

print("All analysis graphs generated!")
