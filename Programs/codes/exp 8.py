import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report
from sklearn.exceptions import UndefinedMetricWarning
import warnings
import os

try:
    from xgboost import XGBClassifier
    xgboost_available = True
except ImportError:
    print("Warning: xgboost library not found. Skipping Extreme Gradient Boosting.")
    xgboost_available = False

warnings.filterwarnings("ignore", category=UndefinedMetricWarning)

try:
    os.chdir(r"C:\Users\HP\Downloads")
    data = pd.read_csv("dataset.csv")
    df = pd.DataFrame(data)

    print("----------- Original Data (Head) -----------")
    print(df.head())

    df_processed = df.drop(['Customer', 'Effective To Date'], axis=1)
    df_processed['Response'] = df_processed['Response'].apply(lambda x: 1 if x == 'Yes' else 0)

    categorical_cols = df_processed.select_dtypes(include=['object']).columns
    print(f"\nFound {len(categorical_cols)} categorical columns to encode.")
    df_processed = pd.get_dummies(df_processed, columns=categorical_cols, drop_first=True)
    print(f"\nData shape after encoding: {df_processed.shape}")

    X = df_processed.drop('Response', axis=1)
    y = df_processed['Response']

    print("\n\n----------- Covariance Matrix (Sample) -----------")
    covariance_matrix = X.cov()
    print(covariance_matrix.iloc[:5, :5])

    print("\n\n----------- Correlation Matrix (Sample) -----------")
    correlation_matrix = X.corr()
    print(correlation_matrix.iloc[:5, :5])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    classifiers = {
        "Support Vector Machine": SVC(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "K-Nearest Neighbors (K=2)": KNeighborsClassifier(n_neighbors=2)
    }

    if xgboost_available:
        classifiers["Extreme Gradient Boosting"] = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)

    results = {}

    print("\n\n----------- Model Performance -----------")
    for name, clf in classifiers.items():
        print(f"\n----- {name} -----")
        if name in ["Support Vector Machine", "K-Nearest Neighbors (K=2)"]:
            clf.fit(X_train_scaled, y_train)
            y_pred = clf.predict(X_test_scaled)
        else:
            clf.fit(X_train, y_train)
            y_pred = clf.predict(X_test)
            
        report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        print(classification_report(y_test, y_pred, zero_division=0))
        
        results[name] = {
            'Accuracy': report['accuracy'],
            'Precision': report['weighted avg']['precision'],
            'Recall': report['weighted avg']['recall'],
            'F1-Score': report['weighted avg']['f1-score']
        }

    results_df = pd.DataFrame(results).T
    print("\n\n----------- Overall Comparison of Classifiers -----------")
    print(results_df)

except FileNotFoundError:
    print(f"Error: 'insurence.csv' not found in the directory E:\collage\python\Data")
    print("Please make sure the file is in that specific folder.")
except Exception as e:
    print(f"An error occurred: {e}")
