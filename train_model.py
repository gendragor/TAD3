"""Обучает выбранный классификатор и проверяет его на validation."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from extract_features import read_features


def make_model(name: str, seed: int):
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=150, min_samples_leaf=2, random_state=seed, n_jobs=4)

    classifier = LogisticRegression(max_iter=1000) if name == "logistic_regression" else SVC(C=3.0)
    return make_pipeline(StandardScaler(), classifier)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("logistic_regression", "svm", "random_forest"), required=True)
    parser.add_argument("--use-augmented", type=str.lower, choices=("true", "false"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    use_augmented = args.use_augmented == "true"

    train_features, train_labels = read_features("training")
    if use_augmented:
        extra_features, extra_labels = read_features("augmented")
        train_features = np.concatenate((train_features, extra_features))
        train_labels = np.concatenate((train_labels, extra_labels))

    model = make_model(args.model, args.seed)
    print(f"Обучаю {args.model} на {len(train_labels)} фотографиях...", flush=True)
    model.fit(train_features, train_labels)

    val_features, val_labels = read_features("validation")
    predictions = model.predict(val_features)
    metrics = {
        "training_images": len(train_labels),
        "validation_images": len(val_labels),
        "validation_accuracy": float(accuracy_score(val_labels, predictions)),
        "validation_f1_macro": float(f1_score(val_labels, predictions, average="macro")),
    }

    model_path = Path("models/model.joblib")
    metrics_path = Path("metrics/train.json")
    model_path.parent.mkdir(exist_ok=True)
    metrics_path.parent.mkdir(exist_ok=True)
    artifact = {"estimator": model, "model": args.model, "use_augmented": use_augmented}
    joblib.dump(artifact, model_path)
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Accuracy на validation: {metrics['validation_accuracy']:.2%}")


if __name__ == "__main__":
    main()
