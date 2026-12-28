from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score, classification_report, confusion_matrix,
    ConfusionMatrixDisplay, precision_recall_curve, roc_auc_score
)

def evaluate_model(model, X_test, y_test, output_dir="reports"):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.50).astype(int)

    metrics = {
        "average_precision": average_precision_score(y_test, probabilities),
        "roc_auc": roc_auc_score(y_test, probabilities),
    }
    report = classification_report(y_test, predictions, target_names=["Genuine", "Fraud"], digits=4)
    (output / "classification_report.txt").write_text(report, encoding="utf-8")

    cm = confusion_matrix(y_test, predictions)
    disp = ConfusionMatrixDisplay(cm, display_labels=["Genuine", "Fraud"])
    disp.plot(values_format="d")
    plt.title("Confusion Matrix — Test Set (threshold = 0.50)")
    plt.tight_layout()
    plt.savefig(output / "confusion_matrix.png", dpi=160)
    plt.close()

    precision, recall, _ = precision_recall_curve(y_test, probabilities)
    plt.figure(figsize=(7, 5))
    plt.plot(recall, precision, label=f"AP = {metrics['average_precision']:.4f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision–Recall Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output / "precision_recall_curve.png", dpi=160)
    plt.close()

    # Permutation importance is model-agnostic and uses held-out examples.
    # A subset keeps the analysis reasonably fast on the large dataset.
    X_imp = X_test.sample(n=min(5000, len(X_test)), random_state=42)
    y_imp = y_test.loc[X_imp.index]
    result = permutation_importance(
        model, X_imp, y_imp, scoring="average_precision",
        n_repeats=3, random_state=42, n_jobs=-1
    )
    importance = pd.DataFrame({
        "feature": X_test.columns,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
    }).sort_values("importance_mean", ascending=False)
    importance.to_csv(output / "feature_importance.csv", index=False)

    top = importance.head(15).sort_values("importance_mean")
    plt.figure(figsize=(8, 6))
    plt.barh(top["feature"], top["importance_mean"], xerr=top["importance_std"])
    plt.xlabel("Decrease in average precision after permutation")
    plt.title("Permutation Feature Importance")
    plt.tight_layout()
    plt.savefig(output / "feature_importance.png", dpi=160)
    plt.close()

    return metrics, report, importance
