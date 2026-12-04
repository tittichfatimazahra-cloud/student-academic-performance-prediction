# 🎓 Student Performance Analysis & Prediction

A Python Machine Learning project designed to analyze student academic performance, compare educational levels, identify subject strengths and weaknesses, and predict students' overall averages using a Random Forest regression model.

## 📌 Project Overview

This project explores educational data through data analysis, visualization, and machine learning.

It aims to:
- Analyze individual student academic performance.
- Estimate students' overall averages.
- Compare academic performance across educational levels.
- Identify the strongest and weakest subjects.
- Evaluate prediction performance using regression metrics.
- Generate visualizations and structured reports.

## 🎯 Objectives

- Develop practical skills in Data Analysis and Machine Learning.
- Apply data preprocessing techniques to educational datasets.
- Build and evaluate a regression model.
- Extract meaningful insights from academic data.
- Create a reproducible and portfolio-ready data science project.

## 🛠️ Technologies

- Python
- Pandas
- Matplotlib
- Scikit-learn
- Random Forest Regression
- Git & GitHub

## 📂 Project Structure

```text
ML_student-performance-analysis/
│
├── data/
│   └── student_grades_dataset.csv
│
├── images/
│   ├── actual_vs_predicted.png
│   ├── class_comparison.png
│   └── subject_analysis.png
│
├── results/
│   ├── class_comparison.csv
│   ├── individual_predictions.csv
│   └── subject_analysis.csv
│
├── main.py
├── requirements.txt
└── README.md
```

## 📊 Dataset

The dataset contains student-related information, academic grades, and educational characteristics.

Subject grades include:

- Mathematics
- Physics and Chemistry
- Life and Earth Sciences
- French
- Arabic
- English
- History and Geography
- Computer Science
- Islamic Education
- Philosophy

The dataset also includes student and educational-level information.

## 🤖 Machine Learning Workflow

1. Load and inspect the dataset.
2. Select relevant features and target variable.
3. Split the dataset into training and testing sets.
4. Handle missing values using `SimpleImputer`.
5. Train a `RandomForestRegressor`.
6. Generate predictions.
7. Evaluate model performance.
8. Analyze academic performance by educational level.
9. Generate visualizations and CSV reports.

## 📈 Model Evaluation

The model is evaluated using:

| Metric | Description |
|---|---|
| MAE | Mean Absolute Error |
| MSE | Mean Squared Error |
| RMSE | Root Mean Squared Error |
| R² | Coefficient of Determination |

These metrics help assess prediction errors and how well the model explains variation in the target variable.

**Important:** If the target average is directly calculated from the same subject grades used as features, the model is reconstructing an existing calculation rather than forecasting future performance. A genuine predictive task should use prior academic information to predict a future average.

## 📉 Visualizations

The project generates:

- Actual vs. Predicted Student Averages
- Academic Performance by Educational Level
- Subject Performance by Educational Level

## 📁 Generated Results

### Individual Predictions
Contains actual averages, predicted averages, and prediction errors for students in the test set.

### Class Comparison
Compares actual and predicted average performance across educational levels.

### Subject Analysis
Shows average subject grades by educational level and helps identify academic strengths and weaknesses.

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/ML_student-performance-analysis.git
```

Navigate to the project directory:

```bash
cd ML_student-performance-analysis
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## ▶️ Run the Project

```bash
python main.py
```

Generated CSV reports will be saved in the `results/` directory, and visualizations will be saved in the `images/` directory.

## 🚀 Future Improvements

- Predict future academic performance using historical grades.
- Compare Random Forest with Linear Regression and other models.
- Perform hyperparameter tuning.
- Add feature importance analysis.
- Build an interactive dashboard using Streamlit.
- Explore student performance patterns and risk factors.

## 👩‍💻 Author

**Fatima Zahra Tittich**

AI Student | Data Analysis & Machine Learning

- GitHub: https://github.com/tittichfatimazahra-cloud
- LinkedIn: https://www.linkedin.com/in/tittich-fatima-zahra
