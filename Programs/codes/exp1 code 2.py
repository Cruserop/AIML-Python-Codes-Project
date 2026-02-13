# Simple Linear Regression with Position_Salaries.csv

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import time

# Load dataset (use double backslashes \\ in Windows path)
dataset = pd.read_csv(r"C:\Users\HP\Downloads\Position_Salaries.csv")

print(dataset.head())  # show first 5 rows to check columns

# Assuming dataset has columns: "Level" (X) and "Salary" (Y)
x = dataset[["Level"]].values   # Independent variable
y = dataset["Salary"].values    # Dependent variable

# Split dataset
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

# Initialize Linear Regression model
regressor = LinearRegression()

# Training time
start_wall = time.time()
start_cpu = time.process_time()

regressor.fit(x_train, y_train)

end_wall = time.time()
end_cpu = time.process_time()

# Predict test results
y_pred = regressor.predict(x_test)

# Evaluate model
mse_value = mean_squared_error(y_test, y_pred)
print("Mean Squared Error:", mse_value)

# Plot results
plt.scatter(x_train, y_train, color='yellow', label="Training data")
plt.scatter(x_test, y_test, color='red', label="Test data")
plt.plot(x_train, regressor.predict(x_train), color='blue', label="Regression line")
plt.title("Level vs Salary")
plt.xlabel("Level")
plt.ylabel("Salary")
plt.legend()
plt.show()

# Training time
print("Wall-clock time:", end_wall - start_wall, "seconds")
print("CPU time:", end_cpu - start_cpu, "seconds")
