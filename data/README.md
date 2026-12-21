<a id="russian-version"></a>

# Каталог данных

[English version](#english-version)

В этом каталоге содержатся инструкции и метаданные обработанных данных, используемых в проекте распознавания жестов рук на основе HaGRID. Исходный архив аннотаций и сгенерированные массивы NumPy хранятся локально и не добавляются в репозиторий.

## 1. Источник данных

- **Набор данных:** [HaGRIDv2 – Hand Gesture Recognition Image Dataset](https://github.com/hukenovs/hagrid)
- **Источник данных проекта:** файлы аннотаций HaGRIDv2, содержащие ключевые точки кисти руки.
- **Выбранные классы жестов:** `like`, `dislike`, `one`, `peace` и `stop`.
- **Представление данных:** 21 ключевая точка кисти, каждая из которых представлена координатами x и y, что даёт 42 числовых признака на одну руку.

В проекте используются аннотации ключевых точек. Для текущих офлайн-экспериментов по машинному обучению скачивать полный набор исходных изображений не требуется.

Лицензия набора данных и условия его использования приведены в [официальном репозитории HaGRID](https://github.com/hukenovs/hagrid). Перед скачиванием или распространением данных необходимо ознакомиться с условиями лицензии и соблюдать их.

## 2. Установка зависимостей

В текущей среде разработки использовался Python 3.13.

Установите зависимости проекта из корневого каталога репозитория:

```bash
python -m pip install -r requirements.txt
```

## 3. Скачивание аннотаций

Выполните из корневого каталога репозитория:

```bash
python src/download_data.py
```

Скрипт скачивает архив `ann.zip` в каталог `hagrid_data/`, расположенный рядом с репозиторием проекта.

Ожидаемая структура каталогов:

```text
ITMO/
└── ml-project/
    ├── hagrid_data/
    │   └── ann.zip
    └── ml-project-team-2/
        ├── src/
        └── data/
```

Если архив уже существует, скачивание пропускается. Путь к архиву также можно явно передать скрипту подготовки данных с помощью параметра `--zip`.

## 4. Изучение и подготовка набора данных

Для просмотра метаданных аннотаций и примера записи выполните:

```bash
python src/inspect_annotations.py
```

Для подготовки выбранного подмножества данных выполните:

```bash
python src/prepare_data.py
```

Скрипт подготовки данных:

- Читает JSON-файлы аннотаций непосредственно из `ann.zip`.
- Выбирает пять классов жестов: `like`, `dislike`, `one`, `peace` и `stop`.
- Проверяет наличие и соответствие меток классов и ключевых точек кисти.
- Сохраняет корректные массивы ключевых точек размерности `(21, 2)` с конечными значениями координат.
- Преобразует 21 пару координат x/y каждой руки в вектор из 42 признаков.
- Использует фиксированное начальное значение генератора случайных чисел (42 по умолчанию) для воспроизводимого отбора образцов.
- Сохраняет исходное разбиение на обучающую, валидационную и тестовую выборки.
- Сохраняет массивы признаков, метки жестов и соответствующие идентификаторы пользователей.

Скрипт отбирает не более указанного количества образцов каждого жеста:

| Выборка | Образцов на класс | Всего образцов |
|---|---:|---:|
| Обучающая | 5 000 | 25 000 |
| Валидационная | 1 000 | 5 000 |
| Тестовая | 1 000 | 5 000 |
| **Итого** | | **35 000** |

Если в классе меньше корректных образцов, чем требуется, скрипт выводит предупреждение с фактическим количеством найденных образцов.

Для использования архива, расположенного по другому пути:

```bash
python src/prepare_data.py --zip "C:/path/to/ann.zip"
```

## 5. Файлы обработанных данных

Скрипт подготовки создаёт девять файлов NumPy в каталоге `data/processed/`:

```text
data/processed/
├── X_train.npy
├── y_train.npy
├── user_train.npy
├── X_val.npy
├── y_val.npy
├── user_val.npy
├── X_test.npy
├── y_test.npy
└── user_test.npy
```

- `X_train.npy`, `X_val.npy`, `X_test.npy`: массивы 42-мерных векторов признаков ключевых точек кисти.
- `y_train.npy`, `y_val.npy`, `y_test.npy`: соответствующие метки жестов.
- `user_train.npy`, `user_val.npy`, `user_test.npy`: исходные идентификаторы пользователей для проверки пересечения выборок по участникам.

При наличии всех необходимых образцов ожидаемые размеры массивов признаков составляют `(25000, 42)` для обучающей выборки и `(5000, 42)` для валидационной и тестовой выборок.

## 6. Проверка обработанных данных

После подготовки выполните:

```bash
python src/validate_data.py
```

Скрипт проверяет:

- Ожидаемые размерности признаков и количество образцов.
- Соответствие количества векторов признаков, меток и идентификаторов пользователей.
- Конечность значений признаков (отсутствие NaN и бесконечностей).
- Наличие пяти ожидаемых классов жестов.
- Сбалансированность классов.
- Отсутствие пропущенных идентификаторов пользователей.
- Наличие точных дубликатов векторов признаков внутри выборок и между ними.
- Пересечение идентификаторов пользователей между обучающей, валидационной и тестовой выборками.

Для выбранного подмножества, используемого в текущих экспериментах, получены следующие результаты проверки:

| Выборка | Образцы | Уникальные пользователи |
|---|---:|---:|
| Обучающая | 25 000 | 7 577 |
| Валидационная | 5 000 | 598 |
| Тестовая | 5 000 | 766 |

В ходе этой проверки точных совпадений векторов признаков и общих идентификаторов пользователей между тремя выборками не обнаружено.

## 7. Связь с ноутбуками машинного обучения

После создания и проверки обработанных массивов запустите ноутбуки из корневого каталога репозитория в следующем порядке:

1. `notebooks/01_EDA.ipynb` — разведочный анализ данных.
2. `notebooks/02_baseline.ipynb` — базовая модель логистической регрессии.
3. `notebooks/03_feature_engineering.ipynb` — формирование признаков на основе ключевых точек.
4. `notebooks/04_model_comparison.ipynb` — сравнение моделей на валидационной выборке.
5. `notebooks/05_hyperparameter_tuning.ipynb` — подбор гиперпараметров и выбор модели на валидационной выборке.
6. `notebooks/06_final_evaluation.ipynb` — итоговая оценка моделей, анализ ошибок, измерение времени предсказания и экспорт модели.

Метрика базовой модели хранится в `results/baseline.json`. Остальные результаты экспериментов сохраняются в каталоге `results/` репозитория.

## 8. Важные замечания

- Не добавляйте исходный архив аннотаций и большие сгенерированные файлы данных в Git.
- Архив `hagrid_data/ann.zip` хранится за пределами репозитория проекта, в соседнем каталоге `hagrid_data/`.
- Каталог `data/processed/` создаётся локально скриптом `src/prepare_data.py`.
- Каждый участник команды может воспроизвести обработанное подмножество, скачав аннотации и запустив скрипты подготовки и проверки данных.
- Тестовая выборка предназначена для итоговой оценки моделей.
- Текущий конвейер обработки данных использует готовые ключевые точки HaGRID. В дальнейшем конвейер обработки кадров веб-камеры будет извлекать ключевые точки из видеопотока и должен применять преобразование признаков, совместимое с 42-мерным представлением, использованным при обучении.

---

<a id="english-version"></a>

# Data Directory

[Русская версия](#russian-version)

This directory contains the instructions and metadata for the processed data used in the HaGRID hand gesture recognition project. The original annotation archive and generated NumPy arrays are stored locally and are not committed to the repository.

## 1. Dataset Source

- **Dataset:** [HaGRIDv2 – Hand Gesture Recognition Image Dataset](https://github.com/hukenovs/hagrid)
- **Source used in this project:** HaGRIDv2 annotation files containing hand landmarks.
- **Selected gesture classes:** `like`, `dislike`, `one`, `peace`, and `stop`.
- **Representation:** 21 hand landmarks, each represented by x and y coordinates, resulting in 42 numerical features per hand.

The project uses the landmark annotations and does not require downloading the full original image dataset for the current offline machine-learning experiments.

Refer to the [official HaGRID repository](https://github.com/hukenovs/hagrid) for the dataset license and usage conditions. Users should review and comply with the license terms before downloading or redistributing the data.

## 2. Install Dependencies

Python 3.13 was used in the current development environment.

From the repository root, install the project dependencies:

```bash
python -m pip install -r requirements.txt
```

## 3. Download Annotations

From the repository root, run:

```bash
python src/download_data.py
```

The script downloads `ann.zip` into a `hagrid_data/` directory located next to the project repository.

Expected directory layout:

```text
ITMO/
└── ml-project/
    ├── hagrid_data/
    │   └── ann.zip
    └── ml-project-team-2/
        ├── src/
        └── data/
```

If the archive already exists, the download is skipped. The archive can also be supplied explicitly to the preparation script using `--zip`.

## 4. Inspect and Prepare the Dataset

To inspect annotation metadata and an example sample:

```bash
python src/inspect_annotations.py
```

To prepare the selected dataset subset:

```bash
python src/prepare_data.py
```

The preparation script:

- Reads the annotation JSON files directly from `ann.zip`.
- Selects the five project classes: `like`, `dislike`, `one`, `peace`, and `stop`.
- Checks that labels and hand landmarks are present and correspond to each other.
- Keeps valid landmark arrays with shape `(21, 2)` and finite coordinate values.
- Flattens each hand's 21 x/y landmark pairs into a 42-feature vector.
- Uses a fixed random seed (42 by default) for reproducible sample selection.
- Preserves the original train, validation, and test split assignments.
- Saves the feature arrays, gesture labels, and corresponding user IDs.

The script selects up to the following number of samples for each gesture:

| Split | Samples per class | Total samples |
|---|---:|---:|
| Train | 5,000 | 25,000 |
| Validation | 1,000 | 5,000 |
| Test | 1,000 | 5,000 |
| **Total** | | **35,000** |

If a class contains fewer valid samples than requested, the script prints a warning with the number found.

To use an annotation archive stored at a different path:

```bash
python src/prepare_data.py --zip "C:/path/to/ann.zip"
```

## 5. Processed Data Files

The preparation script creates nine NumPy files in `data/processed/`:

```text
data/processed/
├── X_train.npy
├── y_train.npy
├── user_train.npy
├── X_val.npy
├── y_val.npy
├── user_val.npy
├── X_test.npy
├── y_test.npy
└── user_test.npy
```

- `X_train.npy`, `X_val.npy`, `X_test.npy`: arrays of 42-dimensional hand landmark feature vectors.
- `y_train.npy`, `y_val.npy`, `y_test.npy`: corresponding gesture labels.
- `user_train.npy`, `user_val.npy`, `user_test.npy`: source user IDs retained for subject-level overlap checks.

The expected feature-array shapes are `(25000, 42)` for training and `(5000, 42)` for validation and test, provided that all requested samples are available.

## 6. Validate the Processed Data

After preparation, run:

```bash
python src/validate_data.py
```

The validation script checks:

- Expected feature dimensions and sample counts.
- Matching numbers of feature vectors, labels, and user IDs.
- Finite feature values (no NaN or infinity).
- Presence of the five expected gesture classes.
- Balanced class counts.
- Missing user IDs.
- Exact duplicate feature vectors within and between splits.
- User ID overlap between train, validation, and test splits.

For the selected subset used in the current experiments, the recorded validation results were:

| Split | Samples | Unique users |
|---|---:|---:|
| Train | 25,000 | 7,577 |
| Validation | 5,000 | 598 |
| Test | 5,000 | 766 |

No exact feature overlap or shared user IDs were found between the three splits in this validation run.

## 7. Relationship to the Machine-Learning Notebooks

After generating and validating the processed arrays, run the notebooks from the repository root in this order:

1. `notebooks/01_EDA.ipynb` — exploratory data analysis.
2. `notebooks/02_baseline.ipynb` — Logistic Regression baseline.
3. `notebooks/03_feature_engineering.ipynb` — landmark feature engineering.
4. `notebooks/04_model_comparison.ipynb` — model comparison using validation data.
5. `notebooks/05_hyperparameter_tuning.ipynb` — hyperparameter search and model selection using validation data.
6. `notebooks/06_final_evaluation.ipynb` — final model evaluation, error analysis, inference-latency measurement, and model export.

The baseline metric is stored in `results/baseline.json`. Further experiment outputs are stored in the repository's `results/` directory.

## 8. Important Notes

- Do not commit the original annotation archive or large generated data files to Git.
- `hagrid_data/ann.zip` is stored outside the project repository, in a sibling `hagrid_data/` directory.
- The `data/processed/` directory is generated locally by `src/prepare_data.py`.
- Each team member can reproduce the processed subset by downloading the annotations and running the preparation and validation scripts.
- The test split is reserved for final model evaluation.
- The current data pipeline uses pre-existing HaGRID landmarks. The later webcam pipeline will extract landmarks from live camera frames and must apply a feature transformation compatible with the 42-feature representation used during training.
