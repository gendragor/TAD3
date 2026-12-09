"""Обучает логистическую регрессию и проверяет её на выборке validation."""

import json
from pathlib import Path

import joblib
import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


CLASSES = ("food", "non_food")


def describe_image(rgb: Image.Image) -> np.ndarray:
    grayscale = rgb.convert("L").resize((16, 16), Image.Resampling.BILINEAR)
    brightness = np.asarray(grayscale).ravel() / 255.0
    pixels = np.asarray(rgb)

    # У каждого канала 16 интервалов яркости. Считаем долю пикселей в каждом.
    pixel_count = pixels.shape[0] * pixels.shape[1]
    histograms = [
        np.bincount((pixels[:, :, channel] // 16).ravel(), minlength=16) / pixel_count
        for channel in range(3)
    ]
    return np.concatenate([brightness, *histograms])


def image_features(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return describe_image(image.convert("RGB"))


def load_split(directory: Path) -> tuple[np.ndarray, list[str]]:
    features = []
    labels = []

    for label in CLASSES:
        class_dir = directory / label
        paths = sorted(path for path in class_dir.glob("*.jpg") if path.is_file())
        if not paths:
            raise SystemExit(f"В {class_dir} не найдены фотографии")

        features.extend(image_features(path) for path in paths)
        labels.extend([label] * len(paths))

    return np.stack(features), labels


def main() -> None:
    data_dir = Path("data/processed")
    print("Читаю обучающую выборку...", flush=True)
    train_features, train_labels = load_split(data_dir / "training")

    # Масштаб признаков определяем только по обучающей выборке.
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    print(f"Обучаю модель на {len(train_labels)} фотографиях...", flush=True)
    model.fit(train_features, train_labels)

    print("Проверяю модель на выборке validation...", flush=True)
    validation_features, validation_labels = load_split(data_dir / "validation")
    predictions = model.predict(validation_features)
    metrics = {
        "model": "logistic_regression",
        "split": "validation",
        "training_images": len(train_labels),
        "validation_images": len(validation_labels),
        "accuracy": float(accuracy_score(validation_labels, predictions)),
        "f1_macro": float(f1_score(validation_labels, predictions, average="macro")),
        "classes": list(CLASSES),
        "confusion_matrix": confusion_matrix(validation_labels, predictions, labels=CLASSES).tolist(),
    }

    model_path = Path("models/baseline.joblib")
    metrics_path = Path("metrics/baseline.json")
    model_path.parent.mkdir(exist_ok=True)
    metrics_path.parent.mkdir(exist_ok=True)
    joblib.dump(model, model_path)
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    print(f"Accuracy: {metrics['accuracy']:.2%}")
    print(f"F1 macro: {metrics['f1_macro']:.4f}")
    print(f"Модель: {model_path}")
    print(f"Метрики: {metrics_path}")


if __name__ == "__main__":
    main()
