import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer

# 1. Load dataset and prepare dataframe
data = load_breast_cancer()
X = data.data
y = data.target
df = pd.DataFrame(X, columns=data.feature_names)
df["target"] = y

# 2. Normalize values (min-max normalization)
X_norm = (X - X.min(axis=0)) / (X.max(axis=0) - X.min(axis=0))

# 3. Split dataset (train, validation, test)
def train_val_test_split(X, y, train_size=0.7, val_size=0.15, test_size=0.15):
    np.random.seed(42)
    indices = np.arange(X.shape[0])
    np.random.shuffle(indices)

    train_end = int(train_size * len(indices))
    val_end = int((train_size + val_size) * len(indices))

    train_idx = indices[:train_end]
    val_idx = indices[train_end:val_end]
    test_idx = indices[val_end:]

    return (X[train_idx], y[train_idx],
            X[val_idx], y[val_idx],
            X[test_idx], y[test_idx])

X_train, y_train, X_val, y_val, X_test, y_test = train_val_test_split(X_norm, y)

# 4. Compare data distribution bell curves
plt.figure(figsize=(12,6))
plt.hist(X_train[:,0], bins=30, alpha=0.5, label="Train", density=True)
plt.hist(X_val[:,0], bins=30, alpha=0.5, label="Validation", density=True)
plt.hist(X_test[:,0], bins=30, alpha=0.5, label="Test", density=True)
plt.legend()
plt.title("Distribution of first feature across Train/Validation/Test")
plt.show()

# 5. Binary classification (Logistic Regression from scratch)
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def compute_loss(y_true, y_pred):
    m = len(y_true)
    return -(1/m) * np.sum(y_true*np.log(y_pred+1e-9) + (1-y_true)*np.log(1-y_pred+1e-9))

# Training loop
lr = 0.01
epochs = 200
n_features = X_train.shape[1]

W = np.zeros(n_features)
b = 0

train_acc_history = []
val_acc_history = []

for epoch in range(epochs):
    # Forward pass
    z = np.dot(X_train, W) + b
    y_pred = sigmoid(z)

    # Gradient computation
    m = len(y_train)
    dw = (1/m) * np.dot(X_train.T, (y_pred - y_train))
    db = (1/m) * np.sum(y_pred - y_train)

    # Update weights
    W -= lr * dw
    b -= lr * db

    # Training accuracy
    y_train_pred = (y_pred >= 0.5).astype(int)
    train_acc = np.mean(y_train_pred == y_train)
    train_acc_history.append(train_acc)

    # Validation accuracy
    y_val_pred = sigmoid(np.dot(X_val, W) + b)
    y_val_pred_class = (y_val_pred >= 0.5).astype(int)
    val_acc = np.mean(y_val_pred_class == y_val)
    val_acc_history.append(val_acc)

# 6. Plot accuracy vs epochs
plt.figure(figsize=(10,5))
plt.plot(range(epochs), train_acc_history, label="Training Accuracy")
plt.plot(range(epochs), val_acc_history, label="Validation Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.title("Epoch vs Accuracy")
plt.legend()
plt.show()

# Final Test Accuracy
y_test_pred = sigmoid(np.dot(X_test, W) + b)
y_test_pred_class = (y_test_pred >= 0.5).astype(int)
test_acc = np.mean(y_test_pred_class == y_test)
print("Final Test Accuracy:", test_acc)
