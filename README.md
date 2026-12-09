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

## Первая модель

Установи зависимости, подготовь фотографии и обучи логистическую регрессию.

```powershell
.\.venv\Scripts\python.exe -m pip install -r .\requirements.txt
.\.venv\Scripts\python.exe -X utf8 .\prepare_dataset.py
.\.venv\Scripts\python.exe -X utf8 .\train_baseline.py
```

Модель обучается на `training` и проверяется на `validation`. Код извлекает из фотографий признаки яркости и цвета. Метрики и матрица ошибок записываются в `metrics/baseline.json`, обученная модель сохраняется в `models/baseline.joblib`.

## Пайплайн DVC

После установки зависимостей и распаковки Food-5K в `data/raw` активируй окружение и запусти пайплайн из корня проекта.

```powershell
. .\.venv\Scripts\Activate.ps1
dvc dag
dvc repro
dvc status
```

`data/raw.dvc` фиксирует версию исходных фотографий. `dvc.yaml` описывает подготовку изображений, аугментацию, извлечение признаков, обучение и итоговую оценку. `dvc repro` выполняет стадии в порядке зависимостей и записывает их версии в `dvc.lock`.

Команда `dvc repro augment` запускает аугментацию. Она сохраняет по одному варианту каждой фотографии из `training` в `data/augmented/training`. Применяются случайное кадрирование, изменение яркости и горизонтальное отражение с вероятностью 50%. Количество копий и `seed` заданы в `params.yaml`.

Если Windows сообщает об отказе в доступе к служебному кешу DVC, задай каталог внутри проекта для текущего терминала.

```powershell
$env:DVC_SITE_CACHE_DIR = Join-Path $PWD '.dvc\tmp\site-cache'
```

## Сравнение моделей

Логистическая регрессия, SVM с ядром RBF и случайный лес обучаются на одинаковых признаках. Стадия `features` подготавливает эти признаки один раз. В каждом эксперименте `train` использует 3 000 оригиналов или 6 000 фотографий вместе с аугментацией. Стадия `evaluate` измеряет качество на общей выборке из 1 000 фотографий.

Запусти по одному эксперименту на каждое сочетание модели и данных. После каждой команды дождись завершения обучения.

```powershell
dvc exp run --name logreg-original -S train.model=logistic_regression -S train.use_augmented=false
dvc exp run --name logreg-augmented -S train.model=logistic_regression -S train.use_augmented=true
dvc exp run --name svm-original -S train.model=svm -S train.use_augmented=false
dvc exp run --name svm-augmented -S train.model=svm -S train.use_augmented=true
dvc exp run --name forest-original -S train.model=random_forest -S train.use_augmented=false
dvc exp run --name forest-augmented -S train.model=random_forest -S train.use_augmented=true
python -X utf8 -m dvc exp show --csv --only-changed |
    ConvertFrom-Csv |
    Where-Object Experiment |
    Select-Object Experiment, training_images, validation_accuracy, accuracy, f1_macro |
    Format-Table -AutoSize
```

`metrics/train.json` содержит показатели на `validation`. `metrics/evaluation.json` и `metrics/confusion_matrix.json` содержат итоговые метрики и матрицу ошибок выбранного эксперимента. Для демонстрации восстанови один эксперимент и классифицируй фотографию.

```powershell
dvc exp apply svm-original
python -X utf8 .\predict.py .\data\processed\evaluation\food\0.jpg
```
