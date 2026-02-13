import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# --- Step 1: Normalize the dataset ---
print("--- Step 1: Normalizing the dataset ---")
# Assumes 'diabetes.csv' is in the same directory or you provide the full path
df = pd.read_csv('diabetes.csv')
X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values
X_normalized = (X - np.min(X, axis=0)) / (np.max(X, axis=0) - np.min(X, axis=0))
print("Dataset normalized successfully.")

# Print the first 5 rows of the normalized dataset
normalized_df = pd.DataFrame(X_normalized, columns=df.columns[:-1])
print("\nFirst 5 rows of the normalized dataset:")
print(normalized_df.head())
print("\n")


# --- Step 2: Split the dataset (70/15/15 split) ---
print("--- Step 2: Splitting the dataset ---")
train_size = int(0.70 * len(X_normalized))
val_size = int(0.15 * len(X_normalized))
test_size = len(X_normalized) - train_size - val_size

X_train, y_train = X_normalized[:train_size], y[:train_size]
X_val, y_val = X_normalized[train_size:train_size + val_size], y[train_size:train_size + val_size]
X_test, y_test = X_normalized[train_size + val_size:], y[train_size + val_size:]
print(f"Dataset split into: \n- Training set size: {len(X_train)} \n- Validation set size: {len(X_val)} \n- Test set size: {len(X_test)}\n")


# --- Step 3: Perform binary classification and evaluate accuracy ---
print("--- Step 3: Performing binary classification from scratch ---")

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def initialize_parameters(dim):
    w = np.zeros((dim, 1))
    b = 0
    return w, b

def propagate(w, b, X, Y):
    m