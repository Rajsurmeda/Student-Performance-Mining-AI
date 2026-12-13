import pandas as pd

# Load dataset
df = pd.read_csv("data/student-mat.csv", sep=";")

# Create target variable
df["risk_low"] = (df["G3"] < 10).astype(int)

# Remove grade leakage columns
X = df.drop(columns=["G1", "G2", "G3", "risk_low"])
y = df["risk_low"]

# Encode categorical features
X_encoded = pd.get_dummies(X, drop_first=True, dtype=int)

print("Original features:", X.shape[1])
print("Encoded features:", X_encoded.shape[1])
print("\nFirst 5 rows:")
print(X_encoded.head())

print("\nTarget distribution:")
print(y.value_counts())

from sklearn.model_selection import train_test_split

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)

print("\nTraining target distribution:")
print(y_train.value_counts())

print("\nTesting target distribution:")
print(y_test.value_counts())

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Train Logistic Regression Model
model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

# Make Predictions
y_pred = model.predict(X_test)

# Evaluate Model
accuracy = accuracy_score(y_test, y_pred)

print("\n--- Logistic Regression Results ---")
print("Accuracy:", accuracy * 100, "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

from sklearn.tree import DecisionTreeClassifier

# Create Decision Tree Model
dt_model = DecisionTreeClassifier(
    max_depth=5,
    random_state=42,
    class_weight="balanced"
)

# Train Model
dt_model.fit(X_train, y_train)

# Make Predictions
dt_pred = dt_model.predict(X_test)

# Evaluate Model
print("\n--- Decision Tree Results ---")

print("Accuracy:", accuracy_score(y_test, dt_pred) * 100, "%")

print("\nClassification Report:")
print(classification_report(y_test, dt_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, dt_pred))


from sklearn.ensemble import RandomForestClassifier

# Create Random Forest Model
rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=8,
    random_state=42,
    class_weight="balanced"
)

# Train Model
rf_model.fit(X_train, y_train)

# Make Predictions
rf_pred = rf_model.predict(X_test)

# Evaluate Model
print("\n--- Random Forest Results ---")

print("Accuracy:", accuracy_score(y_test, rf_pred) * 100, "%")

print("\nClassification Report:")
print(classification_report(y_test, rf_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, rf_pred))


from sklearn.model_selection import cross_val_score

# 5-Fold Cross Validation
cv_scores = cross_val_score(
    dt_model,
    X_encoded,
    y,
    cv=5,
    scoring="f1"
)

print("\n--- Decision Tree 5-Fold Cross Validation ---")

print("Fold Scores:", cv_scores)

print("Average F1 Score:", cv_scores.mean())

print("Standard Deviation:", cv_scores.std())

import matplotlib.pyplot as plt

# Calculate Feature Importance
importance = pd.Series(
    dt_model.feature_importances_,
    index=X_train.columns
)

# Get Top 10 Features
top_features = importance.sort_values(
    ascending=False
).head(10)

print("\n--- Top 10 Important Features ---")
print(top_features)

# Create Visualization
plt.figure(figsize=(10, 6))

top_features.sort_values().plot(
    kind="barh",
    color="purple"
)

plt.title("Top 10 Factors Affecting Student Academic Risk")
plt.xlabel("Feature Importance")
plt.ylabel("Student Factors")

plt.tight_layout()
plt.savefig("feature_importance.png", dpi=300)
plt.show()

print("\nPROJECT EXECUTION COMPLETED!")