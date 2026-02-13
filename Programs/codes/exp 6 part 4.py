import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
data = pd.read_csv(r"E:\Sem 3\AIML\Lab\diabetes.csv")

# Normalize all feature columns (except target)
for feature in data.columns[:-1]:
    col_min, col_max = data[feature].min(), data[feature].max()
    data[feature] = (data[feature] - col_min) / (col_max - col_min)

# Shuffle and split indices
np.random.seed(42)
indices = np.random.permutation(len(data))
total = len(indices)
train_size = int(0.6 * total)
val_size = int(0.2 * total)

train_idx = indices[:train_size]
valid_idx = indices[train_size:train_size + val_size]
test_idx = indices[train_size + val_size:]

# Create splits
train_set = data.iloc[train_idx]
valid_set = data.iloc[valid_idx]
test_set = data.iloc[test_idx]

# Separate features and labels
X_train = np.column_stack([np.ones(train_set.shape[0]), train_set.iloc[:, :-1].values])
y_train = train_set["Outcome"].values.reshape(-1, 1)

X_valid = np.column_stack([np.ones(valid_set.shape[0]), valid_set.iloc[:, :-1].values])
y_valid = valid_set["Outcome"].values.reshape(-1, 1)

# Sigmoid activation
def activation(z):
    return 1.0 / (1.0 + np.exp(-z))

# Initialize params
params = np.zeros((X_train.shape[1], 1))
alpha = 0.1
max_epochs = 1000

train_history, valid_history = [], []

# Training loop
for epoch in range(max_epochs):
    y_hat = activation(X_train @ params)
    grad = (X_train.T @ (y_hat - y_train)) / len(y_train)
    params -= alpha * grad

    # Training accuracy
    train_acc = np.mean((y_hat >= 0.5).astype(int) == y_train)
    train_history.append(train_acc)

    # Validation accuracy
    val_hat = activation(X_valid @ params)
    val_acc = np.mean((val_hat >= 0.5).astype(int) == y_valid)
    valid_history.append(val_acc)

# Plot training accuracy
plt.figure(figsize=(8, 5))
plt.plot(range(1, max_epochs + 1), train_history, color="purple", linestyle="--", label="Training")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training Accuracy Progress")
plt.legend()
plt.grid(True)
plt.show()

# Plot validation accuracy
plt.figure(figsize=(8, 5))
plt.plot(range(1, max_epochs + 1), valid_history, color="orange", linestyle="-.", label="Validation")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Validation Accuracy Progress")
plt.legend()
plt.grid(True)
plt.show()