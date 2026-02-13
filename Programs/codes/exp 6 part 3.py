import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load and Normalize Data
print("Normalizing the dataset...")
file_path = r"E:\Sem 3\AIML\Lab\diabetes.csv"   # <--- Change path if running locally
df = pd.read_csv(file_path)

# Separate features and labels
X = df.iloc[:, :-1].values  # all columns except last
y = df.iloc[:, -1].values   # last column

# Normalize features (Min-Max scaling)
X = (X - X.min(axis=0)) / (X.max(axis=0) - X.min(axis=0))
print("Normalization complete. Shape of data:", X.shape)
print("Normalized dataset (first 5 rows):")
print(pd.DataFrame(X, columns=df.columns[:-1]).head())

# Train/Test/Validation Split
print("\nSplitting the dataset into train, validation, and test sets...")
np.random.seed(42)
indices = np.arange(X.shape[0])
np.random.shuffle(indices)

X = X[indices]
y = y[indices]

train_split = int(0.7 * len(X))
val_split = int(0.85 * len(X))

X_train, y_train = X[:train_split], y[:train_split]
X_val, y_val = X[train_split:val_split], y[train_split:val_split]
X_test, y_test = X[val_split:], y[val_split:]

print("Training set size:", X_train.shape[0])
print("Validation set size:", X_val.shape[0])
print("Test set size:", X_test.shape[0])

# Logistic Regression (from scratch)
print("\nPerforming binary classification using Logistic Regression...")

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def predict(X, weights):
    return sigmoid(np.dot(X, weights))

def compute_accuracy(y_true, y_pred):
    preds = (y_pred >= 0.5).astype(int)
    return np.mean(preds == y_true)

# Add bias term
X_train = np.hstack([np.ones((X_train.shape[0], 1)), X_train])
X_val = np.hstack([np.ones((X_val.shape[0], 1)), X_val])
X_test = np.hstack([np.ones((X_test.shape[0], 1)), X_test])

# Initialize weights
weights = np.zeros(X_train.shape[1])

# Training parameters
lr = 0.1
epochs = 200
train_acc_list = []
val_acc_list = []

# Training loop
for epoch in range(epochs):
    # Predictions
    y_pred = predict(X_train, weights)

    # Gradient Descent update
    gradient = np.dot(X_train.T, (y_pred - y_train)) / len(y_train)
    weights -= lr * gradient

    # Accuracy tracking
    train_acc = compute_accuracy(y_train, predict(X_train, weights))
    val_acc = compute_accuracy(y_val, predict(X_val, weights))
    train_acc_list.append(train_acc)
    val_acc_list.append(val_acc)

print("Training complete.")

# Plot Training & Validation Accuracy
print("\nPlotting training and validation accuracy vs. epochs...")
plt.figure(figsize=(8,5))
plt.plot(range(epochs), train_acc_list, label="Training Accuracy")
plt.plot(range(epochs), val_acc_list, label="Validation Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.title("Epoch vs Accuracy")
plt.legend()
plt.show()

# Final Test Accuracy
test_acc = compute_accuracy(y_test, predict(X_test, weights))
print("Final Test Accuracy:", test_acc)
