{
 "cells": [
  {
   "cell_type": "markdown",
   "id": "mh-1",
   "metadata": {},
   "source": [
    "## Importing libraries"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 1,
   "id": "mh-2",
   "metadata": {},
   "outputs": [],
   "source": [
    "import numpy as np\n",
    "import pandas as pd\n",
    "import matplotlib.pyplot as plt\n",
    "import seaborn as sns\n",
    "\n",
    "from sklearn.model_selection import train_test_split\n",
    "from sklearn.preprocessing import OneHotEncoder, StandardScaler\n",
    "from sklearn.compose import ColumnTransformer\n",
    "from sklearn.pipeline import Pipeline\n",
    "from sklearn.tree import DecisionTreeClassifier, plot_tree\n",
    "from sklearn.metrics import (\n",
    "    accuracy_score,\n",
    "    classification_report,\n",
    "    confusion_matrix\n",
    ")"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "mh-3",
   "metadata": {},
   "source": [
    "## Loading the dataset"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 2,
   "id": "mh-4",
   "metadata": {},
   "outputs": [],
   "source": [
    "df = pd.read_csv(\"Student Social Media And Mental Health Impact.csv\")\n",
    "\n",
    "df[\"Physical_Activity_Hours\"] = df[\"Physical_Activity_Hours\"].clip(lower=0.0)\n",
    "country_counts = df[\"Country\"].value_counts()\n",
    "top_countries = set(country_counts[country_counts >= 50].index)\n",
    "df[\"Country_Grouped\"] = df[\"Country\"].apply(lambda c: c if c in top_countries else \"Other\")\n",
    "\n",
    "def categorize_risk(score):\n",
    "    if score <= 5.5:\n",
    "        return \"High Risk\"\n",
    "    elif score <= 7.0:\n",
    "        return \"Moderate Risk\"\n",
    "    return \"Low Risk\"\n",
    "\n",
    "df[\"Mental_Health_Risk\"] = df[\"Mental_Health_Score\"].apply(categorize_risk)\n",
    "\n",
    "df.head()"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "mh-5",
   "metadata": {},
   "source": [
    "## Understanding the dataset"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 3,
   "id": "mh-6",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "Dataset Shape: (5000, 15)\n\n",
      "Mental Health Risk Distribution:\n",
      "Mental_Health_Risk\n",
      "Moderate Risk    2088\n",
      "High Risk        1639\n",
      "Low Risk         1273\n"
     ]
    }
   ],
   "source": [
    "print(\"Dataset Shape:\", df.shape)\n",
    "print(\"\\nDataset Information:\")\n",
    "df.info()\n",
    "print(\"\\nStatistical Summary:\")\n",
    "display(df.describe())\n",
    "print(\"\\nMental Health Risk Distribution:\")\n",
    "print(df[\"Mental_Health_Risk\"].value_counts())"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "mh-7",
   "metadata": {},
   "source": [
    "## Checking missing values and duplicates"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 4,
   "id": "mh-8",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "Missing Values:\n",
      "Age                        0\n",
      "Gender                     0\n",
      "Country                    0\n",
      "Academic_Level             0\n",
      "Most_Used_Platform         0\n",
      "Purpose_Of_Use             0\n",
      "Avg_Daily_Usage_Hours      0\n",
      "Daily_Unlocks              0\n",
      "Study_Hours                0\n",
      "Physical_Activity_Hours    0\n",
      "Sleep_Hours_Per_Night      0\n",
      "Stress_Level               0\n",
      "Mental_Health_Score        0\n",
      "Country_Grouped            0\n",
      "Mental_Health_Risk         0\n\n",
      "Duplicate Rows:\n",
      "2\n"
     ]
    }
   ],
   "source": [
    "print(\"Missing Values:\")\n",
    "print(df.isnull().sum())\n",
    "print(\"\\nDuplicate Rows:\")\n",
    "print(df.duplicated().sum())"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "mh-9",
   "metadata": {},
   "source": [
    "## Visualize feature distributions (Histograms)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 5,
   "id": "mh-10",
   "metadata": {},
   "outputs": [],
   "source": [
    "num_cols = [\n",
    "    \"Age\",\n",
    "    \"Avg_Daily_Usage_Hours\",\n",
    "    \"Daily_Unlocks\",\n",
    "    \"Study_Hours\",\n",
    "    \"Physical_Activity_Hours\",\n",
    "    \"Sleep_Hours_Per_Night\",\n",
    "    \"Mental_Health_Score\"\n",
    "]\n",
    "\n",
    "df[num_cols].hist(figsize=(12, 8), bins=20, edgecolor=\"black\")\n",
    "plt.suptitle(\"Feature Distributions\", fontsize=14)\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "mh-11",
   "metadata": {},
   "source": [
    "## Feature correlations (Heatmap)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 6,
   "id": "mh-12",
   "metadata": {},
   "outputs": [],
   "source": [
    "plt.figure(figsize=(9, 7))\n",
    "sns.heatmap(df[num_cols].corr(), annot=True, fmt=\".2f\", cmap=\"coolwarm\", square=True)\n",
    "plt.title(\"Correlation Heatmap\")\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "mh-13",
   "metadata": {},
   "source": [
    "## Train-test split"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 7,
   "id": "mh-14",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "Training set shape: (4000, 12)\n",
      "Testing set shape: (1000, 12)\n"
     ]
    }
   ],
   "source": [
    "num_features = [\n",
    "    \"Age\",\n",
    "    \"Avg_Daily_Usage_Hours\",\n",
    "    \"Daily_Unlocks\",\n",
    "    \"Study_Hours\",\n",
    "    \"Physical_Activity_Hours\",\n",
    "    \"Sleep_Hours_Per_Night\"\n",
    "]\n",
    "\n",
    "cat_features = [\n",
    "    \"Gender\",\n",
    "    \"Country_Grouped\",\n",
    "    \"Academic_Level\",\n",
    "    \"Most_Used_Platform\",\n",
    "    \"Purpose_Of_Use\",\n",
    "    \"Stress_Level\"\n",
    "]\n",
    "\n",
    "X = df[num_features + cat_features]\n",
    "y = df[\"Mental_Health_Risk\"]\n",
    "\n",
    "X_train, X_test, y_train, y_test = train_test_split(\n",
    "    X, y, test_size=0.2, random_state=42, stratify=y\n",
    ")\n",
    "\n",
    "print(\"Training set shape:\", X_train.shape)\n",
    "print(\"Testing set shape:\", X_test.shape)"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "mh-15",
   "metadata": {},
   "source": [
    "## Training Decision Tree Classifier"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 8,
   "id": "mh-16",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "Model trained successfully.\n"
     ]
    }
   ],
   "source": [
    "preprocessor = ColumnTransformer([\n",
    "    (\"num\", StandardScaler(), num_features),\n",
    "    (\"cat\", OneHotEncoder(handle_unknown=\"ignore\", sparse_output=False), cat_features)\n",
    "])\n",
    "\n",
    "model = Pipeline([\n",
    "    (\"preprocessor\", preprocessor),\n",
    "    (\"classifier\", DecisionTreeClassifier(max_depth=6, random_state=42))\n",
    "])\n",
    "\n",
    "model.fit(X_train, y_train)\n",
    "y_pred = model.predict(X_test)\n",
    "\n",
    "print(\"Model trained successfully.\")"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "mh-17",
   "metadata": {},
   "source": [
    "## Evaluating model performance"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 9,
   "id": "mh-18",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "Accuracy: 0.8460\n\n",
      "Classification Report:\n",
      "               precision    recall  f1-score   support\n\n",
      "    High Risk       0.82      0.94      0.88       328\n",
      "     Low Risk       0.87      0.86      0.86       255\n",
      "Moderate Risk       0.86      0.76      0.81       417\n\n",
      "     accuracy                           0.85      1000\n",
      "    macro avg       0.85      0.85      0.85      1000\n",
      " weighted avg       0.85      0.85      0.84      1000\n\n"
     ]
    }
   ],
   "source": [
    "accuracy = accuracy_score(y_test, y_pred)\n",
    "print(f\"Accuracy: {accuracy:.4f}\")\n",
    "\n",
    "print(\"\\nClassification Report:\")\n",
    "print(classification_report(y_test, y_pred))\n",
    "\n",
    "labels = [\"Low Risk\", \"Moderate Risk\", \"High Risk\"]\n",
    "cm = confusion_matrix(y_test, y_pred, labels=labels)\n",
    "plt.figure(figsize=(6, 4.5))\n",
    "sns.heatmap(cm, annot=True, fmt=\"d\", cmap=\"Blues\", xticklabels=labels, yticklabels=labels)\n",
    "plt.title(\"Confusion Matrix\")\n",
    "plt.xlabel(\"Predicted\")\n",
    "plt.ylabel(\"Actual\")\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "mh-19",
   "metadata": {},
   "source": [
    "## Visualizing the Decision Tree"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 10,
   "id": "mh-20",
   "metadata": {},
   "outputs": [],
   "source": [
    "ohe = model.named_steps[\"preprocessor\"].named_transformers_[\"cat\"]\n",
    "feature_names = num_features + list(ohe.get_feature_names_out(cat_features))\n",
    "dt = model.named_steps[\"classifier\"]\n",
    "\n",
    "plt.figure(figsize=(20, 10))\n",
    "plot_tree(\n",
    "    dt,\n",
    "    feature_names=feature_names,\n",
    "    class_names=dt.classes_,\n",
    "    filled=True,\n",
    "    rounded=True,\n",
    "    max_depth=3,\n",
    "    fontsize=9\n",
    ")\n",
    "plt.title(\"Decision Tree Visualization (Top 3 Levels)\")\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "name": "python",
   "version": "3.10.0"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 4
}
