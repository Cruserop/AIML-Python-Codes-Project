import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv(r"E:\Sem 3\AIML\Lab\Problem_Statement_iris_.csv")

print("Missing values in dataset:\n", df.isnull().sum())

df = df.fillna(df.mean(numeric_only=True))
df = df.sample(frac=1, random_state=42).reset_index(drop=True)
df.to_csv("Problem_Statement_iris_filled.csv", index=False)

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.scatter(df["sepal_length"], df["sepal_width"], c=df["plant"], cmap="viridis")
plt.xlabel("Sepal Length")
plt.ylabel("Sepal Width")
plt.title("Sepal Length vs Sepal Width")

plt.subplot(1, 2, 2)
plt.scatter(df["petal_length"], df["petal_width"], c=df["plant"], cmap="viridis")
plt.xlabel("Petal Length")
plt.ylabel("Petal Width")
plt.title("Petal Length vs Petal Width")

plt.tight_layout()
plt.show()

features = df.drop("plant", axis=1)
labels = df["plant"]

features_normalized = (features - features.min()) / (features.max() - features.min())
df_normalized = features_normalized.copy()
df_normalized["plant"] = labels

print("\nFirst 5 rows of normalized dataset:")
print(df_normalized.head())

train_ratio = 0.56
val_ratio = 0.14
test_ratio = 0.30

n_total = len(df_normalized)
n_train = int(n_total * train_ratio)
n_val = int(n_total * val_ratio)

train_set = df_normalized.iloc[:n_train]
val_set = df_normalized.iloc[n_train:n_train+n_val]
test_set = df_normalized.iloc[n_train+n_val:]

print(f"Total samples: {n_total}")
print(f"Train set size: {len(train_set)}")
print(f"Validation set size: {len(val_set)}")
print(f"Test set size: {len(test_set)}")

plt.figure(figsize=(10, 6))
sns.kdeplot(train_set["sepal_length"], label="Train", fill=True, color="blue")
sns.kdeplot(val_set["sepal_length"], label="Validation", fill=True, color="orange")
sns.kdeplot(test_set["sepal_length"], label="Test", fill=True, color="green")

plt.title("Distribution of Sepal Length across Train/Validation/Test")
plt.xlabel("Sepal Length")
plt.ylabel("Density")
plt.legend()
plt.show()
