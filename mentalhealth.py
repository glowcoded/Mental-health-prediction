import warnings
warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# 1. Load Dataset
df = pd.read_csv("Student Social Media And Mental Health Impact.csv")
print("Shape:", df.shape)
print("Missing values:", df.isnull().sum().sum())

# 2. Preprocessing & Target Engineering
df["Physical_Activity_Hours"] = df["Physical_Activity_Hours"].clip(lower=0.0)
country_counts = df["Country"].value_counts()
top_countries = set(country_counts[country_counts >= 50].index)
df["Country_Grouped"] = df["Country"].apply(lambda c: c if c in top_countries else "Other")


def categorize_risk(score):
    if score <= 5.5:
        return "High Risk"
    elif score <= 7.0:
        return "Moderate Risk"
    return "Low Risk"


df["Mental_Health_Risk"] = df["Mental_Health_Score"].apply(categorize_risk)

num_features = [
    "Age",
    "Avg_Daily_Usage_Hours",
    "Daily_Unlocks",
    "Study_Hours",
    "Physical_Activity_Hours",
    "Sleep_Hours_Per_Night",
]
cat_features = [
    "Gender",
    "Country_Grouped",
    "Academic_Level",
    "Most_Used_Platform",
    "Purpose_Of_Use",
    "Stress_Level",
]
features = num_features + cat_features

X = df[features]
y = df["Mental_Health_Risk"]

# 3. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), num_features),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_features),
])

# 4. Train Decision Tree Classifier
dt_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", DecisionTreeClassifier(max_depth=8, random_state=42)),
])
dt_model.fit(X_train, y_train)
y_pred = dt_model.predict(X_test)

# 5. Evaluate Performance
print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
print("Precision:", round(precision_score(y_test, y_pred, average="weighted"), 4))
print("Recall:", round(recall_score(y_test, y_pred, average="weighted"), 4))
print("F1-Score:", round(f1_score(y_test, y_pred, average="weighted"), 4))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# 6. Save Overview Image (Confusion Matrix + Correlation Heatmap)
sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
labels = ["Low Risk", "Moderate Risk", "High Risk"]
cm = confusion_matrix(y_test, y_pred, labels=labels)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=axes[0])
axes[0].set_title("Decision Tree Confusion Matrix")
axes[0].set_xlabel("Predicted Risk Level")
axes[0].set_ylabel("Actual Risk Level")

corr_cols = [
    "Avg_Daily_Usage_Hours",
    "Daily_Unlocks",
    "Study_Hours",
    "Physical_Activity_Hours",
    "Sleep_Hours_Per_Night",
    "Mental_Health_Score",
]
sns.heatmap(df[corr_cols].corr(), annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, square=True, ax=axes[1])
axes[1].set_title("Feature Correlation Matrix")

plt.tight_layout()
plt.savefig("mental_health_overview.png", dpi=200)
plt.show()
