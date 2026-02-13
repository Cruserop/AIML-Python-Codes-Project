# Train Test Validation

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("C:\\Users\\ronak\\Downloads\\Problem_Statement_iris_.csv")

plt.figure(figsize=(12, 5))

df.fillna(df.mean(numeric_only=True))

df = df.sample(frac=1, random_state=42).reset_index(drop=True)

df.to_csv("Problem_Statement_iris_filled.csv", index=False)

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
