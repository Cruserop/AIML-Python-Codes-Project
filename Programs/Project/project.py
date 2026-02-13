import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

file_path = r"D:\Sem 3\AIML\Project\placement_dataset.csv"
df = pd.read_csv(file_path)

print("\n Dataset Loaded Successfully!\n")
print(df.head())

le = LabelEncoder()
for col in ["Gender", "Extracurriculars", "Placed"]:
    df[col] = le.fit_transform(df[col])

X = df.drop("Placed", axis=1)
y = df["Placed"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = RandomForestClassifier(n_estimators=120, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("\n Model Accuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")
print("\nClassification Report:\n", classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix")
plt.show()

importances = pd.Series(model.feature_importances_, index=X.columns)
importances.sort_values().plot(kind="barh", color="purple")
plt.title("Feature Importance")
plt.show()

sample_20 = df.sample(20, random_state=42)
X_sample = sample_20.drop("Placed", axis=1)
y_actual_num = sample_20["Placed"]

X_sample_scaled = scaler.transform(X_sample)
y_pred_num = model.predict(X_sample_scaled)

y_actual_text = ["Yes" if x == 1 else "No" for x in y_actual_num]
y_pred_text = ["Yes" if x == 1 else "No" for x in y_pred_num]

results = pd.DataFrame({
    "Actual": y_actual_text,
    "Predicted": y_pred_text
})

print("\n Random 20 Predictions:\n")
print(results.reset_index(drop=True))

sample_accuracy = (results["Actual"] == results["Predicted"]).mean() * 100
print("\n Random 20 Accuracy:", round(sample_accuracy, 2), "%")

actual_yes = results["Actual"].value_counts().get("Yes", 0)
actual_no = results["Actual"].value_counts().get("No", 0)
pred_yes = results["Predicted"].value_counts().get("Yes", 0)
pred_no = results["Predicted"].value_counts().get("No", 0)

labels = ["Actual Yes", "Actual No", "Predicted Yes", "Predicted No"]
values = [actual_yes, actual_no, pred_yes, pred_no]
colors = ["green", "red", "blue", "orange"]

plt.figure(figsize=(7,5))
plt.bar(labels, values, color=colors, alpha=0.8)
plt.title("Actual vs Predicted (Placement Prediction)")
plt.ylabel("Number of Students")
plt.show()
