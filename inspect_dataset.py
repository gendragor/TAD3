"""Показывает, сколько изображений каждого класса в трёх выборках Food-5K."""

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "data_dir", type=Path, nargs="?", default=Path("data/raw"),
        help="папка, в которой лежат training, validation и evaluation",
    )
    data_dir = parser.parse_args().data_dir

    print(f"{'Выборка':<12} {'Еда':>6} {'Не еда':>7} {'Всего':>6}")
    total = 0
    for split in ("training", "validation", "evaluation"):
        split_dir = data_dir / split
        if not split_dir.is_dir():
            parser.error(f"Папка не найдена: {split_dir}")

        # Имя папки определяет класс каждого изображения в этой версии Food-5K.
        food_count = sum(1 for path in (split_dir / "food").glob("*.jpg") if path.is_file())
        non_food_count = sum(1 for path in (split_dir / "non_food").glob("*.jpg") if path.is_file())
        if not food_count or not non_food_count:
            parser.error(f"В {split_dir} нужны папки food и non_food с файлами .jpg")

        split_total = food_count + non_food_count
        total += split_total
        print(f"{split:<12} {food_count:>6} {non_food_count:>7} {split_total:>6}")

    print(f"\nВсего изображений: {total}")


if __name__ == "__main__":
    main()
