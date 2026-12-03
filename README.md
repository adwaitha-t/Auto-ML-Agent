# AutoML Agent 🤖

An automated machine learning application that helps users train, evaluate, and compare machine learning models without writing extensive ML code.

## Overview

AutoML Agent simplifies the machine learning workflow by allowing users to upload a dataset, select a target column, choose a task type, and automatically run multiple machine learning models.

The application compares model performance and identifies the best-performing model based on the selected evaluation metric.

## Features

- Upload datasets in CSV or Excel format
- Preview uploaded data
- Inspect missing values
- Select the target column
- Choose between classification and regression
- Automatically preprocess numerical and categorical features
- Train and compare multiple machine learning models
- Display evaluation metrics
- Identify the best-performing model
- Generate an automated analysis of the results
- Download the trained model

## Tech Stack

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Matplotlib

## Machine Learning Models

### Classification
- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier

### Regression
- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/adwaitha-t/Auto-ML-Agent.git
```

### 2. Navigate to the project directory

```bash
cd Auto-ML-Agent
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the virtual environment

For Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

## Run the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

The application will open in your browser.

## How to Use

1. Upload a CSV or Excel dataset.
2. Select the target column you want to predict.
3. Choose classification or regression.
4. Click the button to run AutoML.
5. Review the model comparison and evaluation results.
6. Download the trained model.

## Project Structure

```text
Auto-ML-Agent/
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Future Improvements

- Add feature importance analysis
- Support additional machine learning algorithms
- Add hyperparameter tuning
- Improve model explainability
- Add experiment tracking

## Author

**Adwaitha**

GitHub: [adwaitha-t](https://github.com/adwaitha-t)
