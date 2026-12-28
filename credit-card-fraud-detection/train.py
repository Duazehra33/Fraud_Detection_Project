from pathlib import Path
import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, roc_auc_score
from src.data_preparation import load_and_prepare_data
from src.modeling import build_search
from src.evaluation import evaluate_model

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "creditcard.csv"
MODEL_PATH = ROOT / "models" / "best_fraud_pipeline.joblib"
REPORT_DIR = ROOT / "reports"

def main():
    REPORT_DIR.mkdir(exist_ok=True)
    (ROOT / "models").mkdir(exist_ok=True)

    X_train, X_test, y_train, y_test, summary = load_and_prepare_data(DATA_PATH)
    print("\nDATA SUMMARY")
    for key, value in summary.items():
        print(f"{key}: {value}")

    search, X_tune, y_tune = build_search(X_train, y_train)

    # Compare the four algorithm families using cross-validated search results.
    cv_results = pd.DataFrame(search.cv_results_)
    comparison = cv_results[[
        "param_classifier", "mean_test_score", "std_test_score", "rank_test_score"
    ]].copy()
    comparison["model"] = comparison["param_classifier"].apply(
        lambda estimator: estimator.__class__.__name__
    )
    comparison = comparison.sort_values("rank_test_score")
    comparison.to_csv(REPORT_DIR / "model_comparison.csv", index=False)

    print("\nBEST MODEL:", search.best_estimator_.named_steps["classifier"].__class__.__name__)
    print("BEST CV AVERAGE PRECISION:", round(search.best_score_, 5))
    print("BEST PARAMETERS:", search.best_params_)

    # Refit the selected configuration on every row in the training split.
    best_model = clone(search.best_estimator_)
    best_model.fit(X_train, y_train)

    metrics, report, importance = evaluate_model(best_model, X_test, y_test, REPORT_DIR)
    print("\nHELD-OUT TEST METRICS")
    for name, value in metrics.items():
        print(f"{name}: {value:.5f}")
    print("\nCLASSIFICATION REPORT\n", report)
    print("\nTOP FEATURES\n", importance.head(10).to_string(index=False))

    joblib.dump(best_model, MODEL_PATH)
    print(f"\nSaved model to: {MODEL_PATH}")

if __name__ == "__main__":
    main()
