"""Сохраняет признаки изображений, которые используются во всех экспериментах."""

from pathlib import Path

import numpy as np


FEATURES_DIR = Path("data/features")


def read_features(split: str) -> tuple[np.ndarray, np.ndarray]:
    with np.load(FEATURES_DIR / f"{split}.npz") as data:
        return data["features"], data["labels"]


def main() -> None:
    from train_baseline import load_split

    processed = Path("data/processed")
    sources = {
        "training": processed / "training",
        "validation": processed / "validation",
        "evaluation": processed / "evaluation",
        "augmented": Path("data/augmented/training"),
    }
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    for split, directory in sources.items():
        features, labels = load_split(directory)
        np.savez(FEATURES_DIR / f"{split}.npz", features=features, labels=labels)
        print(f"{split}: {len(labels)} фотографий, {features.shape[1]} признака", flush=True)


if __name__ == "__main__":
    main()
