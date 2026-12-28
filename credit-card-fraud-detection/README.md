# Credit Card Fraud Detection

An end-to-end imbalanced-classification project for the Devixo Solutions Week 3 AI/ML internship task. It compares four machine-learning algorithms, performs randomized hyperparameter optimization with stratified cross-validation, evaluates fraud detection performance, analyzes feature importance, saves the best pipeline, and provides a Streamlit interface.

## Dataset

Use the Kaggle **Credit Card Fraud Detection** dataset by the Machine Learning Group (ULB):
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Download `creditcard.csv` and place it at:

`data/creditcard.csv`

The commonly distributed dataset contains 284,807 transactions and a binary `Class` target (`1` = fraud, `0` = genuine). The notebook/script checks the actual file and reports its dimensions. The CSV is not included in this repository because it is large and subject to Kaggle's dataset terms.

## Project structure

```text
credit-card-fraud-detection/
├── app.py
├── train.py
├── requirements.txt
├── README.md
├── data/
│   └── creditcard.csv              # download separately from Kaggle
├── models/
│   └── best_fraud_pipeline.joblib  # generated after training
├── reports/
│   ├── model_comparison.csv        # generated after training
│   ├── classification_report.txt  # generated after training
│   ├── confusion_matrix.png       # generated after training
│   ├── precision_recall_curve.png # generated after training
│   └── feature_importance.png     # generated after training
└── src/
    ├── __init__.py
    ├── data_preparation.py
    ├── modeling.py
    └── evaluation.py
```

## Setup (Windows PowerShell)

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run this for the current terminal only:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Alternatively, skip activation and use the environment's interpreter directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train.py
```

## Train and evaluate

After placing the CSV in `data/`:

```powershell
python train.py
```

Training performs:
1. Dataset loading, missing-value handling, duplicate removal, and target validation.
2. Feature engineering (`Amount_log1p`) and stratified train/test splitting.
3. Four-model comparison: Logistic Regression, Decision Tree, Random Forest, and HistGradientBoosting.
4. SelectKBest feature selection inside each pipeline.
5. A separate RandomizedSearchCV run for each of the four model families, using StratifiedKFold on a stratified tuning sample. Average precision is used because fraud is rare.
6. Refit of the selected pipeline on the complete training partition.
7. Test evaluation, feature-importance analysis, and model persistence with Joblib.

The tuning sample controls computation time; the final selected pipeline is refit using all training rows. The held-out test partition is not used for model selection.

## Run the Streamlit app

```powershell
streamlit run app.py
```

The app loads `models/best_fraud_pipeline.joblib`. Train the model first. Enter transaction feature values to receive a fraud-risk score and threshold-based classification.

**Important:** The interface is an educational demonstration, not a production payment authorization system. Do not enter real cardholder information. The model expects the anonymized `V1`–`V28`, `Time`, and `Amount` fields used by the dataset.

## Evaluation choices

Accuracy alone is misleading for this highly imbalanced dataset. The project reports precision, recall, F1-score, ROC-AUC, and especially average precision (area under the precision-recall curve). The default classification threshold is 0.50; in real fraud operations it should be selected using validation data, fraud-loss costs, and investigation capacity.

## Reproducibility

The random seed is fixed in the training code. Package versions are specified with minimum versions; for a formal submission, record the exact environment versions used to run the experiment.
