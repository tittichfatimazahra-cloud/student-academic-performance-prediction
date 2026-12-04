import os
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA_PATH = "data/student_grades_dataset.csv"
TARGET = "moyenne_generale"

SUBJECT_FEATURES = [
    "note_mathematiques",
    "note_physique_chimie",
    "note_sciences_vie_terre",
    "note_francais",
    "note_arabe",
    "note_anglais",
    "note_histoire_geographie",
    "note_informatique",
    "note_education_islamique",
    "note_philosophie",
]

# 1. Load and validate data
df = pd.read_csv(DATA_PATH)
required = SUBJECT_FEATURES + [TARGET, "niveau"]
missing = [column for column in required if column not in df.columns]
if missing:
    raise ValueError(f"Missing required columns in CSV: {missing}")

print("STUDENT DATA")
print(df.head())

# 2. Select features and target
# NOTE: If moyenne_generale is calculated from these subject grades,
    # this is target leakage / a formula-reconstruction task, not a
# meaningful forecast of future performance.
X = df[SUBJECT_FEATURES].copy()
y = df[TARGET].copy()

# 3. Train/test split
train_X, test_X, train_y, test_y = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# 4. Preprocessing + model
model = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="mean")),
        (
            "model",
            RandomForestRegressor(
                n_estimators=200,
                random_state=42,
                n_jobs=-1,
            ),
        ),
    ]
)
model.fit(train_X, train_y)
predictions = model.predict(test_X)

# 5. Evaluate
mae = mean_absolute_error(test_y, predictions)
mse = mean_squared_error(test_y, predictions)
rmse = mean_squared_error(test_y, predictions) ** 0.5
r2 = r2_score(test_y, predictions)

print("\\n--- MODEL PERFORMANCE ---")
print(f"MAE  : {mae:.2f}")
print(f"MSE  : {mse:.2f}")
print(f"RMSE : {rmse:.2f}")
print(f"R²   : {r2:.2f}")

# 6. Individual predictions (test set only)
os.makedirs("results", exist_ok=True)
os.makedirs("images", exist_ok=True)

result_columns = ["niveau"]
if "student_id" in df.columns:
    result_columns.insert(0, "student_id")

results = df.loc[test_X.index, result_columns].copy()
results["actual_average"] = test_y
results["predicted_average"] = predictions
results["prediction_error"] = (
    results["actual_average"] - results["predicted_average"]
)
results["absolute_error"] = results["prediction_error"].abs()
results.to_csv("results/individual_predictions.csv", index=False)

# 7. Class performance comparison
class_results = (
    results.groupby("niveau")
    .agg(
        number_of_students=("actual_average", "count"),
        actual_average=("actual_average", "mean"),
        predicted_average=("predicted_average", "mean"),
    )
    .round(2)
)

print("\nCLASS PERFORMANCE COMPARISON")
print(class_results)

class_results.to_csv("results/class_comparison.csv")

# 8. Class comparison visualization
os.makedirs("images", exist_ok=True)
plt.figure(figsize=(10, 6))
class_results[["actual_average", "predicted_average"]].plot(
    kind="bar", ax=plt.gca()
)
plt.title("Academic Performance by Educational Level")
plt.xlabel("Educational Level")
plt.ylabel("Average Grade")
plt.xticks(rotation=0)
plt.legend(["Actual Average", "Predicted Average"])
plt.tight_layout()
plt.savefig("images/class_comparison.png")
plt.show()
plt.close()  # Ferme la figure pour libérer la mémoire

# 9. Subject analysis (basé sur les notes initiales)
subject_analysis = df.groupby("niveau")[SUBJECT_FEATURES].mean().round(2)

print("\nSUBJECT PERFORMANCE BY LEVEL")
print(subject_analysis)

for niveau, row in subject_analysis.iterrows():
  best_subject = row.idxmax()
  worst_subject = row.idxmin()
  print(f"\n{niveau}")
  print("Best subject:", best_subject)
  print("Weakest subject:", worst_subject)

subject_analysis.to_csv("results/subject_analysis.csv")

# 10. Visualize Subject analysis
plt.figure(figsize=(14, 7))
subject_analysis.T.plot(kind="bar", ax=plt.gca())
plt.title("Subject Performance by Educational Level")
plt.xlabel("Subjects")
plt.ylabel("Average Grade")
plt.xticks(rotation=45, ha="right")
plt.legend(title="Educational Level")
plt.tight_layout()
plt.savefig("images/subject_analysis.png")
plt.show()
plt.close()