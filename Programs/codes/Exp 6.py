import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# --- Step 1: Normalize the dataset ---
print("--- Step 1: Normalizing the dataset ---")
df = pd.read_csv('E:\Sem 3\AIML\Lab\diabetes.csv')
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
    m = X.shape[0]
    A = sigmoid(np.dot(X, w) + b)
    cost = (-1/m) * np.sum(Y * np.log(A) + (1-Y) * np.log(1-A))
    dw = (1/m) * np.dot(X.T, (A - Y))
    db = (1/m) * np.sum(A - Y)
    return {"dw": dw, "db": db}, np.squeeze(cost)

def predict(w, b, X):
    A = sigmoid(np.dot(X, w) + b)
    return (A > 0.5).astype(int)

def optimize(w, b, X_train, Y_train, X_val, Y_val, num_iterations, learning_rate):
    train_accuracies = []
    val_accuracies = []
    epochs = []

    print("Starting model training...")
    for i in range(num_iterations):
        grads, cost = propagate(w, b, X_train, Y_train.reshape(-1,1))
        w = w - learning_rate * grads["dw"]
        b = b - learning_rate * grads["db"]

        if i % 500 == 0:
            Y_prediction_train = predict(w, b, X_train)
            train_acc = 100 - np.mean(np.abs(Y_prediction_train - Y_train.reshape(-1,1))) * 100
            train_accuracies.append(train_acc)

            Y_prediction_val = predict(w, b, X_val)
            val_acc = 100 - np.mean(np.abs(Y_prediction_val - y_val.reshape(-1,1))) * 100
            val_accuracies.append(val_acc)

            epochs.append(i)
            print(f"Epoch {i}: Train Accuracy = {train_acc:.2f}%, Validation Accuracy = {val_acc:.2f}%")
    
    print("Model training completed.")
    return {"w": w, "b": b}, train_accuracies, val_accuracies, epochs

def model(X_train, Y_train, X_val, Y_val, X_test, Y_test, num_iterations=5000, learning_rate=0.01):
    w, b = initialize_parameters(X_train.shape[1])
    params, train_acc, val_acc, epochs = optimize(w, b, X_train, Y_train, X_val, Y_val, num_iterations, learning_rate)
    
    Y_prediction_test = predict(params["w"], params["b"], X_test)
    test_accuracy = 100 - np.mean(np.abs(Y_prediction_test - Y_test.reshape(-1,1))) * 100
    print(f"\nFinal Test Accuracy on unseen data: {test_accuracy:.2f}%\n")
    
    return train_acc, val_acc, epochs

# Run the model
train_accuracies, val_accuracies, epochs = model(X_train, y_train, X_val, y_val, X_test, y_test)


# --- Step 4: Plot epoch v/s training and validation accuracy ---
print("--- Step 4: Generating and showing the accuracy plot ---")
plt.figure(figsize=(10, 6))
plot_epochs = range(0, 5000, 500)
plt.plot(plot_epochs, train_accuracies, marker='o', label='Training Accuracy')
plt.plot(plot_epochs, val_accuracies, marker='o', label='Validation Accuracy')
plt.title('Epoch vs. Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy (%)')
plt.legend()
plt.grid(True)
plt.show()
print("Plot generation complete.")