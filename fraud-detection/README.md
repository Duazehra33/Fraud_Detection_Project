# FraudGuard – PaySim Fraud Detection System

An end-to-end machine-learning project developed as part of the **Devixo Solutions Week 3 AI/ML Internship**. FraudGuard is designed to detect suspicious financial transactions using the PaySim synthetic mobile-money dataset.

The project combines machine-learning techniques, data preprocessing, model evaluation, interactive visualizations, and Explainable AI (XAI) to provide an interactive fraud detection application using Streamlit.

## Dataset

This project uses the **PaySim Synthetic Financial Dataset for Fraud Detection**.

**Kaggle Dataset:**  
https://www.kaggle.com/datasets/ealaxi/paysim1

The dataset file used in this project begins with:

`PS_20174392719_...`

It is stored inside the `data/` directory.

### Dataset Description

PaySim is a synthetic mobile-money transaction dataset generated using a simulator that models real-world financial transaction patterns.

Important dataset features include:

| Feature | Description |
|---|---|
| `step` | Time unit representing a transaction step |
| `type` | Transaction type, such as CASH-IN, CASH-OUT, DEBIT, PAYMENT, or TRANSFER |
| `amount` | Transaction amount |
| `nameOrig` | Customer initiating the transaction |
| `oldbalanceOrg` | Origin account balance before the transaction |
| `newbalanceOrig` | Origin account balance after the transaction |
| `nameDest` | Destination account |
| `oldbalanceDest` | Destination account balance before the transaction |
| `newbalanceDest` | Destination account balance after the transaction |
| `isFraud` | Target variable: 1 for fraudulent and 0 for legitimate transactions |
| `isFlaggedFraud` | Indicates whether a transaction was flagged by the original system |

**Target variable:** `isFraud`

The dataset is highly imbalanced, with fraudulent transactions representing a small proportion of total transactions. Therefore, precision, recall, F1-score, and precision-recall analysis are important evaluation measures.

## Project Structure

The following structure reflects the files and folders visible in the current project:

```text
fraud-detection/
│
├── data/
│   ├── PS_20174392719_...csv
│── Fraud Detection/
│
├── images/
│
├── models/
│   ├── best_fraud_pipeline...
│   └── paysim_fraudguard...
│
├── reports/
│
├── src/
│   ├── __init__.py
│   ├── data_preparation.py
│   ├── evaluation.py
│   └── modeling.py
│
├── app.py
├── train.py
├── requirements_paysim.txt
├── README.md
├── .gitignore
└── Fraud Detection...
```


## Technologies Used

- **Python:** Core programming language.
- **Pandas:** Data loading, preprocessing, and manipulation.
- **NumPy:** Numerical operations.
- **Scikit-learn:** Machine-learning algorithms, model training, and evaluation.
- **Streamlit:** Interactive web application.
- **Plotly:** Interactive data visualizations.
- **SHAP:** Model explainability and feature contribution analysis.
- **LIME:** Local explanations for individual predictions.
- **Joblib:** Model serialization and loading.

## Main Project Components

### 1. Data Preparation

The `src/data_preparation.py` module handles dataset preparation and preprocessing.

Its responsibilities include:
- Loading the PaySim dataset.
- Handling missing or inconsistent values.
- Preparing input features and the target variable.
- Preparing data for machine-learning models.

### 2. Model Development

The `src/modeling.py` module contains the machine-learning modeling functionality.

The project uses a trained fraud detection pipeline to classify transactions and estimate their fraud probabilities.

### 3. Model Evaluation

The `src/evaluation.py` module supports model evaluation.

Relevant evaluation measures include:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Average Precision
- Confusion Matrix

### 4. Model Training

The `train.py` script is the main training entry point.

It is responsible for executing the training workflow defined in the project modules and generating the trained model artifacts.

### 5. Streamlit Application

The `app.py` file provides the interactive FraudGuard application.

Its functionality includes:

- Fraud detection and transaction analysis.
- Fraud probability estimation.
- Risk-level classification.
- Interactive charts and visualizations.
- Prediction results.
- Explainable AI visualizations using SHAP and LIME.
- User-friendly dashboard interface.

### 6. Explainable AI (XAI)

FraudGuard uses two explainability techniques to make machine-learning predictions easier to interpret.

**SHAP (SHapley Additive exPlanations)**

- Explains how individual features contribute to predictions.
- Supports local and global feature-importance analysis.
- Helps identify factors influencing fraud predictions.

**LIME (Local Interpretable Model-agnostic Explanations)**

- Explains individual transaction predictions.
- Uses a local surrogate model to approximate the behavior of the trained model.
- Highlights features influencing a particular prediction.

Both methods help users understand model behavior but do not guarantee that a prediction is correct.

## Installation and Setup

### Requirements

- Python 3.10 or later
- Visual Studio Code
- pip
- PaySim dataset downloaded from Kaggle

### Step 1: Create a Virtual Environment

Open the project folder in VS Code and execute:

```powershell
py -m venv .venv
```

### Step 2: Activate the Environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 3: Resolve PowerShell Execution Policy Issues

If PowerShell blocks activation, execute:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate the environment again:

```powershell
.\.venv\Scripts\Activate.ps1
```

Alternatively, use the environment's Python interpreter directly.

### Step 4: Install Dependencies

The project contains a PaySim-specific requirements file:

```powershell
python -m pip install --upgrade pip
pip install -r requirements_paysim.txt
```

## Running the Project

### Step 1: Train the Model

Ensure that the PaySim dataset is available in the `data/` directory.

Run:

```powershell
python train.py
```

The training script executes the training workflow and saves model artifacts according to the paths configured in the project.

### Step 2: Launch the Application

Run:

```powershell
python -m streamlit run app.py
```

The FraudGuard application will open in your default web browser.

Ensure that the model paths configured in `app.py` match the actual saved model files inside `models/`.

## Model Evaluation

Fraud detection is an imbalanced-classification problem. Accuracy alone cannot properly represent model performance.

The project uses the following metrics:

- **Precision:** Measures how many transactions predicted as fraudulent are actually fraudulent.
- **Recall:** Measures how many actual fraudulent transactions are detected.
- **F1-Score:** Balances precision and recall.
- **ROC-AUC:** Measures the ability to distinguish between fraudulent and legitimate transactions.
- **Average Precision:** Evaluates precision-recall performance.
- **Confusion Matrix:** Displays true positives, true negatives, false positives, and false negatives.

## Project Objectives

The main objectives of FraudGuard are:

1. Develop a machine-learning-based financial fraud detection system.
2. Work with highly imbalanced financial transaction data.
3. Identify suspicious transactions using predictive modeling.
4. Evaluate fraud detection performance using appropriate metrics.
5. Integrate SHAP and LIME for model explainability.
6. Build an interactive Streamlit dashboard for transaction analysis.
7. Improve the interpretability of machine-learning predictions.

## Important Considerations

- PaySim is a synthetic dataset, not actual customer transaction data.
- The target variable is `isFraud`, not `Class`.
- The dataset is highly imbalanced.
- Post-transaction information should be assessed for potential data leakage before using it in a real-time prediction system.
- SHAP and LIME explain model behavior; they do not establish whether a transaction is genuinely fraudulent.
- FraudGuard is an educational and demonstration project, not a production financial authorization system.
- Never enter real customer or financial information into the application.

## Conclusion

FraudGuard demonstrates the integration of machine learning, data visualization, and Explainable AI in financial fraud detection.

By combining transaction analysis, fraud-risk prediction, and SHAP/LIME explanations in an interactive Streamlit application, the project aims to make suspicious transaction analysis more understandable and accessible.