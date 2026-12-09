"""Подготавливает изображения Food-5K к обучению."""

from pathlib import Path

from PIL import Image


def main() -> None:
    raw_dir = Path("data/raw")
    processed_dir = Path("data/processed")
    image_size = (64, 64)

    photos = sorted(path for path in raw_dir.glob("*/*/*.jpg") if path.is_file())
    if not photos:
        raise SystemExit("В data/raw не найдены фотографии")

    for photo in photos:
        relative_path = photo.relative_to(raw_dir)
        output_path = processed_dir / relative_path
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with Image.open(photo) as image:
            resized = image.convert("RGB").resize(image_size, Image.Resampling.BILINEAR)
            resized.save(output_path, quality=90)

    print(f"Подготовлено фотографий: {len(photos)}")
    print(f"Размер: {image_size[0]} × {image_size[1]} пикселей")


if __name__ == "__main__":
    main()
