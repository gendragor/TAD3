"""Проверяет сохранённую модель на итоговой выборке evaluation."""

import json
from pathlib import Path

import joblib
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from extract_features import read_features
from train_baseline import CLASSES


def main() -> None:
    artifact = joblib.load("models/model.joblib")
    features, labels = read_features("evaluation")
    predictions = artifact["estimator"].predict(features)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="macro", zero_division=0
    )
    metrics = {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1),
        "evaluation_images": len(labels),
    }
    matrix = {
        "classes": list(CLASSES),
        "matrix": confusion_matrix(labels, predictions, labels=CLASSES).tolist(),
    }

    metrics_dir = Path("metrics")
    metrics_dir.mkdir(exist_ok=True)
    (metrics_dir / "evaluation.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    (metrics_dir / "confusion_matrix.json").write_text(
        json.dumps(matrix, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"Проверено фотографий: {len(labels)}")
    print(f"Accuracy на evaluation: {metrics['accuracy']:.2%}")
    print(f"F1 macro на evaluation: {metrics['f1_macro']:.4f}")


if __name__ == "__main__":
    main()
