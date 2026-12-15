# Mental-health-prediction
# Mental Health Prediction

![Mental Health Overview](mental_health_overview.png)

## Overview

This project demonstrates an end-to-end machine learning workflow using the **Student Social Media And Mental Health Impact** dataset. It explores the dataset through Exploratory Data Analysis (EDA), visualizes relationships and correlations between features, and builds classification models to predict mental health risk levels.

## Objectives

* Understand the fundamentals of supervised machine learning.
* Perform Exploratory Data Analysis (EDA).
* Visualize feature distributions and correlations.
* Train a Decision Tree Classifier (and compare with ensemble classification).
* Evaluate model performance using classification metrics.

## Dataset

The dataset contains **5,000 student records** across **13 attributes**, grouped into three mental health risk levels derived from `Mental_Health_Score` (0–10 scale):

* **Low Risk** (`Mental_Health_Score > 7.0` — 1,273 samples)
* **Moderate Risk** (`5.6 <= Mental_Health_Score <= 7.0` — 2,088 samples)
* **High Risk** (`Mental_Health_Score <= 5.5` — 1,639 samples)

It includes demographic, digital usage, and lifestyle features such as `Age`, `Gender`, `Country`, `Academic_Level`, `Most_Used_Platform`, `Purpose_Of_Use`, `Avg_Daily_Usage_Hours`, `Daily_Unlocks`, `Study_Hours`, `Physical_Activity_Hours`, `Sleep_Hours_Per_Night`, and `Stress_Level`.

## Technologies Used

* Python
* NumPy
* Pandas
* Matplotlib
* Seaborn
* Scikit-learn
* Jupyter Notebook

## Machine Learning Workflow

1. Data Collection
2. Data Understanding and EDA
3. Data Preprocessing
4. Feature Selection
5. Train-Test Split
6. Model Selection
7. Model Training
8. Model Evaluation
9. Prediction

## Algorithm

Decision Tree Classifier (benchmark: **83.30%** test accuracy, **0.8314** weighted F1-score; Random Forest benchmark: **90.50%** test accuracy).

## Evaluation

The model is evaluated using accuracy, precision, recall, F1-score, and a confusion matrix on a stratified 80/20 train-test split (`4,000` training samples and `1,000` test samples).

## How to Run

1. Clone this repository.
2. Install dependencies using `pip install -r requirements.txt`.
3. Open `Mental_Health_Prediction.ipynb` in Jupyter Notebook.
4. Execute the cells sequentially.

## Learning Outcome

This project provides practical experience with the fundamental stages of a supervised machine learning project, from understanding raw data to training and evaluating a classification model.
