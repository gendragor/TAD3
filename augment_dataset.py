"""Создаёт преобразованные варианты обучающих фотографий Food-5K."""

import argparse
import random
from pathlib import Path

from PIL import Image, ImageEnhance, ImageOps


def make_variant(image: Image.Image, rng: random.Random) -> Image.Image:
    width, height = image.size
    crop_fraction = rng.uniform(0.88, 0.97)
    crop_width = max(1, round(width * crop_fraction))
    crop_height = max(1, round(height * crop_fraction))
    left = rng.randint(0, width - crop_width)
    top = rng.randint(0, height - crop_height)

    crop = image.crop((left, top, left + crop_width, top + crop_height))
    variant = crop.resize(image.size, Image.Resampling.BILINEAR)
    if rng.random() < 0.5:
        variant = ImageOps.mirror(variant)
    return ImageEnhance.Brightness(variant).enhance(rng.uniform(0.85, 1.15))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--copies-per-image", type=int, required=True)
    args = parser.parse_args()
    if args.copies_per_image < 1:
        parser.error("--copies-per-image должно быть не меньше 1")

    training_dir = Path("data/processed/training")
    output_dir = Path("data/augmented/training")
    photos = sorted(path for path in training_dir.glob("*/*.jpg") if path.is_file())
    if not photos:
        parser.error(f"В {training_dir} не найдены фотографии")

    rng = random.Random(args.seed)
    for photo in photos:
        class_dir = output_dir / photo.parent.name
        class_dir.mkdir(parents=True, exist_ok=True)
        with Image.open(photo) as source:
            image = source.convert("RGB")
            for index in range(1, args.copies_per_image + 1):
                variant = make_variant(image, rng)
                variant.save(class_dir / f"{photo.stem}_aug{index}.jpg", quality=90)

    print(f"Исходных обучающих фотографий: {len(photos)}")
    print(f"Создано вариантов: {len(photos) * args.copies_per_image}")
    print(f"Папка: {output_dir}")


if __name__ == "__main__":
    main()
