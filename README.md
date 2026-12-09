# Практическая работа № 3. Food-5K

Вариант № 2. Задача — классифицировать фотографии по двум классам, `food` и `non_food`.

## Данные

Скачай ZIP с [Food-5K на Kaggle](https://www.kaggle.com/datasets/trolukovich/food5k-image-dataset) и положи его в `data/food5k.zip`. В архиве три выборки, `training` для обучения, `validation` для выбора настроек и `evaluation` для итоговой проверки.

## Первый запуск в PowerShell

В папке проекта создай окружение Python, распакуй архив и запусти подсчёт изображений.

```powershell
py -3.12 -m venv .venv
Expand-Archive -LiteralPath .\data\food5k.zip -DestinationPath .\data\raw
.\.venv\Scripts\python.exe .\inspect_dataset.py
```

Скрипт показывает число изображений каждого класса по выборкам. Ожидаемые итоги — 3 000 для `training`, 1 000 для `validation` и 1 000 для `evaluation`.
