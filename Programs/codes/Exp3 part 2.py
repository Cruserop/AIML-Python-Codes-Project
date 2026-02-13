import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

file_path = r"E:\Sem 3\AIML\Lab\height_age_gender_dataset.csv"
df = pd.read_csv(file_path)

le_gender = LabelEncoder()
df['Gender'] = le_gender.fit_transform(df['Gender'])

le_tall = LabelEncoder()
df['Tall_or_Not'] = le_tall.fit_transform(df['Tall_or_Not'])

X = df[["Age", "Height_cm", "Gender"]].values
y = df["Tall_or_Not"].values.reshape(-1, 1)

x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

sc_x = StandardScaler()
x_train = sc_x.fit_transform(x_train)
x_test = sc_x.transform(x_test)

sc_y = StandardScaler()
y_train = sc_y.fit_transform(y_train)

class MyLogisticRegression:
    def __init__(self, n_features):
        self.weights = np.zeros(n_features)
        self.bias = 0.0
    
    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    def predict_proba(self, X):
        return self.sigmoid(np.dot(X, self.weights) + self.bias)
    
    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)

    def compute_gradients(self, x, y_true, y_pred):
        difference = y_pred - y_true.ravel()
        gradient_b = np.mean(difference)
        gradients_w = np.matmul(x.T, difference) / len(x)
        return gradients_w, gradient_b

    def update_model_parameters(self, error_w, error_b, lr=0.1):
        self.weights = self.weights - lr * error_w
        self.bias = self.bias - lr * error_b
    
    def fit(self, X, y, epochs=1000, lr=0.1):
        for _ in range(epochs):
            y_pred = self.predict_proba(X)
            grad_w, grad_b = self.compute_gradients(X, y, y_pred)
            self.update_model_parameters(grad_w, grad_b, lr)

clf = MyLogisticRegression(n_features=x_train.shape[1])
clf.fit(x_train, y_train, epochs=2000, lr=0.1)

y_pred = clf.predict(x_test)

age_min, age_max = X[:,0].min() - 5, X[:,0].max() + 5
height_min, height_max = X[:,1].min() - 5, X[:,1].max() + 5
xx, yy = np.meshgrid(np.linspace(age_min, age_max, 300),
                     np.linspace(height_min, height_max, 300))

gender_val = np.ones_like(xx.ravel())
age_height_grid = np.c_[xx.ravel(), yy.ravel(), gender_val]

age_height_scaled = sc_x.transform(age_height_grid)
Z = clf.predict(age_height_scaled)
Z = Z.reshape(xx.shape)

plt.figure(figsize=(8,6))
plt.contourf(xx, yy, Z, alpha=0.3, cmap="coolwarm")
sns.scatterplot(x=X[:,0], y=X[:,1], hue=df["Tall_or_Not"], palette="coolwarm", edgecolor="k")
plt.xlabel("Age")
plt.ylabel("Height (cm)")
plt.title("Classification Boundary (Manual Logistic Regression)")
plt.show()
