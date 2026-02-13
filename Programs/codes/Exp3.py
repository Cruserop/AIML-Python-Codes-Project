import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import numpy as np

file_path = r"E:\Sem 3\AIML\Lab\height_age_gender_dataset.csv"
df = pd.read_csv(file_path)

le_gender = LabelEncoder()
df['Gender'] = le_gender.fit_transform(df['Gender'])

le_tall = LabelEncoder()
df['Tall_or_Not'] = le_tall.fit_transform(df['Tall_or_Not'])

X = df[["Age", "Height_cm", "Gender"]]
y = df["Tall_or_Not"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

clf = LogisticRegression()
clf.fit(X_train, y_train)

age_min, age_max = X["Age"].min() - 5, X["Age"].max() + 5
height_min, height_max = X["Height_cm"].min() - 5, X["Height_cm"].max() + 5
xx, yy = np.meshgrid(np.linspace(age_min, age_max, 300),
                     np.linspace(height_min, height_max, 300))

age_height_grid = np.c_[xx.ravel(), yy.ravel(), np.ones_like(xx.ravel())]
age_height_grid_df = pd.DataFrame(age_height_grid, columns=["Age", "Height_cm", "Gender"])
age_height_scaled = scaler.transform(age_height_grid_df)

Z = clf.predict(age_height_scaled)
Z = Z.reshape(xx.shape)

plt.figure(figsize=(8,6))
plt.contourf(xx, yy, Z, alpha=0.3, cmap="coolwarm")
sns.scatterplot(x=X["Age"], y=X["Height_cm"], hue=y, palette="coolwarm", edgecolor="k")
plt.xlabel("Age")
plt.ylabel("Height (cm)")
plt.title("Classification Boundary (Logistic Regression)")
plt.show()
