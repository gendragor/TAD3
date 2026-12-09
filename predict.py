"""Классифицирует одну фотографию с помощью модели выбранного эксперимента."""

import argparse
from pathlib import Path

import joblib
from PIL import Image

from train_baseline import describe_image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    args = parser.parse_args()

    artifact = joblib.load("models/model.joblib")
    with Image.open(args.image) as image:
        processed = image.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
        features = describe_image(processed)
    prediction = artifact["estimator"].predict(features.reshape(1, -1))[0]
    print(f"Модель: {artifact['model']}")
    print(f"Аугментация: {'да' if artifact['use_augmented'] else 'нет'}")
    print(f"Предсказание: {prediction}")


if __name__ == "__main__":
    main()
