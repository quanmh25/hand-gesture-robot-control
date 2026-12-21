<a id="russian-version"></a>

# Распознавание жестов рук в реальном времени для управления роботом

[English version](#english-version)

## Описание

В рамках проекта разрабатывается система машинного обучения для распознавания пяти статических жестов рук и их использования в качестве команд управления мобильным роботом в среде моделирования. Для обучения и оценки нескольких классификаторов используются ключевые точки кисти из набора данных HaGRIDv2.

В качестве итоговой модели выбран многослойный перцептрон (MLP), использующий 42 координаты ключевых точек кисти (21 точка × x/y). Модель была выбрана по результатам на валидационной выборке, а затем оценена на независимой тестовой выборке. На текущем этапе офлайн-экспериментов MLP достигла accuracy **0.9964** и F1-macro **0.9964** на тестовой выборке, допустив **18 ошибок на 5 000 образцах**.

**Текущий статус проекта:** завершены ноутбуки 01–06, офлайн-оценка и экспорт модели. Распознавание жестов с веб-камеры в реальном времени и интеграция с роботом в Webots запланированы на следующий этап и пока не включены в результаты.

### Видео демонстрация

Полная демонстрация системы распознавания жестов рук с веб-камеры и управления мобильным роботом в симуляционной среде Webots доступна по ссылке:

▶️ [Посмотреть видео демонстрации на YouTube](https://youtu.be/GHMNYKbLHsQ)

## Данные

В проекте используется подвыборка [набора данных HaGRIDv2 для распознавания жестов рук](https://github.com/hukenovs/hagrid).

Используются пять классов жестов: `like`, `dislike`, `one`, `peace` и `stop`. Подготовленная подвыборка содержит **35 000 образцов**:

| Выборка | Образцов на класс | Всего образцов |
|---|---:|---:|
| Обучающая | 5 000 | 25 000 |
| Валидационная | 1 000 | 5 000 |
| Тестовая | 1 000 | 5 000 |
| **Итого** | | **35 000** |

Каждый образец представлен **42 числовыми признаками**, полученными путём преобразования координат x/y 21 ключевой точки кисти в одномерный вектор. Исходное разделение HaGRID на обучающую, валидационную и тестовую выборки сохранено. Источник данных, инструкции по загрузке, подготовке и проверке описаны в [`data/README.md`](data/README.md).

## Структура репозитория

```text
ml-project-team-2/
├── data/
│   ├── README.md
│   └── processed/                 # Создаётся локально; не включается в Git
├── models/
│   ├── best_model.joblib          # Экспортированная итоговая модель
│   └── model_metadata.json        # Конфигурация и метаданные модели
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_baseline.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_model_comparison.ipynb
│   ├── 05_hyperparameter_tuning.ipynb
│   └── 06_final_evaluation.ipynb
├── results/                       # Метрики и результаты экспериментов
├── src/
│   ├── download_data.py
│   ├── inspect_annotations.py
│   ├── prepare_data.py
│   ├── validate_data.py
│   ├── features.py
│   └── preprocessing.py
├── tests/
│   ├── test_features.py
│   └── test_preprocessing.py
├── report.pdf
├── presentation.pdf
├── requirements.txt
├── README.md
├── TASK.md
├── HOWTO.md
└── TEAM.md
```

### Порядок работы с ноутбуками

1. `01_EDA.ipynb` — исследовательский анализ данных, распределения классов, координат ключевых точек и качества данных.
2. `02_baseline.ipynb` — обучение и оценка базовой модели логистической регрессии.
3. `03_feature_engineering.ipynb` — формирование и исследование представлений признаков ключевых точек кисти.
4. `04_model_comparison.ipynb` — сравнение логистической регрессии, SVM, Random Forest и MLP на валидационной выборке с различными наборами признаков.
5. `05_hyperparameter_tuning.ipynb` — подбор гиперпараметров на валидационной выборке и выбор итоговой конфигурации.
6. `06_final_evaluation.ipynb` — оценка выбранной и остальных сравниваемых конфигураций на тестовой выборке, анализ ошибок MLP, измерение времени предсказания и экспорт выбранной модели MLP.

## Запуск

### 1. Установка зависимостей

Выполните команды из корневого каталога репозитория:

```bash
python -m pip install -r requirements.txt
```

В текущей среде разработки использовался Python 3.13.

### 2. Загрузка и подготовка данных

Архив аннотаций должен находиться в каталоге `hagrid_data`, расположенном рядом с репозиторием:

```text
ITMO/
└── ml-project/
    ├── hagrid_data/
    │   └── ann.zip
    └── ml-project-team-2/
```

Загрузите аннотации и сформируйте массивы обработанных данных:

```bash
python src/download_data.py
python src/inspect_annotations.py
python src/prepare_data.py
python src/validate_data.py
```

Если архив находится в другом месте, скрипт `prepare_data.py` позволяет явно указать путь к нему:

```bash
python src/prepare_data.py --zip "C:/path/to/ann.zip"
```

### 3. Запуск ноутбуков

Откройте репозиторий в Jupyter или VS Code и выполните ноутбуки от `01_EDA.ipynb` до `06_final_evaluation.ipynb` в указанном выше порядке. Массивы обработанных данных необходимо сформировать до запуска использующих их ноутбуков.

Ноутбуки содержат последовательность экспериментов и сохранённые результаты выполнения ячеек. Итоговая модель и результаты экспериментов экспортируются в каталоги `models/` и `results/`.

## Результаты

Результат базовой модели логистической регрессии сохранён в [`results/baseline.json`](results/baseline.json). В таблице представлены итоговые результаты на тестовой выборке, зафиксированные в ноутбуке 06:

| Конфигурация модели | F1-macro на тесте | Время обучения |
|---|---:|---:|
| MLP (42 признака) | 0.9964 | 2.51 с |
| SVM (42 признака) | 0.9968 | 0.62 с |
| Random Forest (42 признака) | 0.9962 | 1.83 с |
| Логистическая регрессия (52 признака) | 0.9964 | 0.18 с |
| Логистическая регрессия (42 признака) | 0.9964 | 0.34 с |

MLP была выбрана до итогового тестирования на основе результатов валидации и подобранных гиперпараметров. Результаты на тестовой выборке приведены для итоговой оценки и сравнения; они не использовались для пересмотра выбора модели.

Выбранная конфигурация MLP использует 42 признака, один скрытый слой со 100 нейронами, `alpha=0.001` и `learning_rate_init=0.01`. На независимой тестовой выборке получены следующие результаты:

- Accuracy на тестовой выборке: **0.9964**
- F1-macro на тестовой выборке: **0.9964**
- Ошибочные предсказания: **18 / 5 000**
- Среднее время предсказания для одного образца: **0.20371 мс** (включая формирование признаков и классификацию, согласно сохранённым результатам ноутбука 06)

Экспортированная модель сохранена в `models/best_model.joblib`, а её метаданные — в `models/model_metadata.json`.

Это результаты офлайн-классификации по ключевым точкам. Результаты распознавания с веб-камеры в реальном времени и управления роботом в Webots будут добавлены после реализации и тестирования этих компонентов.

## Использование LLM-ассистентов

ChatGPT использовался в качестве помощника при разработке проекта для объяснения концепций машинного обучения и кода, проверки логики реализации, интерпретации результатов экспериментов и улучшения технической документации. Команда несёт ответственность за проверку кода, экспериментальных результатов и итоговых решений проекта, а также за способность объяснить все компоненты проекта на защите.

## Команда

| Участник | GitHub | Вклад |
|---|---|---|
| Ндлову Сибусисо | `parsnipQ` | Сравнение моделей машинного обучения, анализ их производительности и оценка результатов. |
| Май Хоанг Куан | `quanmh25` | Настройка гиперпараметров, финальная оценка моделей, анализ результатов, разработка системы распознавания жестов в реальном времени и интеграция с Webots. |
| Басиони Абдельсалам Али Абдельсалам | `Basyony1` | Исследовательский анализ данных, изучение распределений, визуализация и анализ характеристик датасета. |
| Боврджи Тамим Махер Мохаммед | `tameem12300` | Предварительная обработка данных, разработка и извлечение признаков, подготовка данных для обучения моделей. |
| Као Ван Хиен | `CaoVanHien` | Первоначальное исследование структуры и качества данных, создание симуляционной среды мобильного робота в Webots. |

<a id="english-version"></a>

# Real-Time Hand Gesture Recognition for Robot Control

[Русская версия](#russian-version)

## Description

This project develops a machine-learning pipeline for recognizing five static hand gestures and using them as commands for a mobile robot in a simulated environment. The project uses hand landmarks from the HaGRIDv2 dataset to train and evaluate several classifiers.

The selected model is an MLP classifier using 42 hand-landmark coordinates (21 landmarks × x/y). It was selected using validation performance and then evaluated on the independent test split. In the current offline machine-learning stage, the MLP achieved a test accuracy of **0.9964** and a test macro F1-score of **0.9964**, with **18 incorrect predictions out of 5,000 test samples**.

**Current project status:** notebooks 01–06 and the offline model evaluation/export stage have been completed. Real-time webcam inference and Webots robot integration are planned next and are not yet included in the current results.

### Video Demonstration

A complete demonstration of real-time hand gesture recognition using a webcam and mobile robot control in the Webots simulation environment is available below:

▶️ [Watch the project demonstration on YouTube](https://youtu.be/GHMNYKbLHsQ)

## Data

The project uses a selected subset of the [HaGRIDv2 hand gesture recognition dataset](https://github.com/hukenovs/hagrid).

Five gesture classes are used: `like`, `dislike`, `one`, `peace`, and `stop`. The prepared subset contains **35,000 samples** in total:

| Split | Samples per class | Total samples |
|---|---:|---:|
| Train | 5,000 | 25,000 |
| Validation | 1,000 | 5,000 |
| Test | 1,000 | 5,000 |
| **Total** | | **35,000** |

Each sample is represented by **42 numerical features**, obtained by flattening the x/y coordinates of 21 hand landmarks. The original HaGRID train/validation/test split structure is preserved. See [`data/README.md`](data/README.md) for the source, download instructions, preparation steps, and validation details.


## Repository Structure

```text
ml-project-team-2/
├── data/
│   ├── README.md
│   └── processed/                 # Generated locally; not committed
├── models/
│   ├── best_model.joblib          # Exported selected model
│   └── model_metadata.json        # Model configuration/metadata
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_baseline.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_model_comparison.ipynb
│   ├── 05_hyperparameter_tuning.ipynb
│   └── 06_final_evaluation.ipynb
├── results/                       # Metrics and experiment outputs
├── src/
│   ├── download_data.py
│   ├── inspect_annotations.py
│   ├── prepare_data.py
│   ├── validate_data.py
│   ├── features.py
│   └── preprocessing.py
├── tests/
│   ├── test_features.py
│   └── test_preprocessing.py
├── report.pdf
├── presentation.pdf
├── requirements.txt
├── README.md
├── TASK.md
├── HOWTO.md
└── TEAM.md
```

### Notebook workflow

1. `01_EDA.ipynb` — explores the selected dataset, its class distribution, landmark coordinates, and data quality.
2. `02_baseline.ipynb` — trains and evaluates the Logistic Regression baseline.
3. `03_feature_engineering.ipynb` — constructs and examines the hand-landmark feature representations used in the experiments.
4. `04_model_comparison.ipynb` — compares Logistic Regression, SVM, Random Forest, and MLP using the validation split and different feature sets.
5. `05_hyperparameter_tuning.ipynb` — tunes model hyperparameters using the validation split and selects the final configuration.
6. `06_final_evaluation.ipynb` — evaluates the selected configuration and the comparison configurations on the test split, analyzes MLP errors, measures inference latency, and exports the selected MLP model.


## Usage

### 1. Install dependencies

Run commands from the repository root:

```bash
python -m pip install -r requirements.txt
```

Python 3.13 was used in the current development environment.

### 2. Download and prepare the data

The annotation archive is expected in a sibling directory named `hagrid_data`:

```text
ITMO/
└── ml-project/
    ├── hagrid_data/
    │   └── ann.zip
    └── ml-project-team-2/
```

Download the annotations and generate the processed arrays:

```bash
python src/download_data.py
python src/inspect_annotations.py
python src/prepare_data.py
python src/validate_data.py
```

If the archive is stored elsewhere, `prepare_data.py` supports an explicit archive path:

```bash
python src/prepare_data.py --zip "C:/path/to/ann.zip"
```

### 3. Run the notebooks

Open the repository in Jupyter or VS Code and execute notebooks `01_EDA.ipynb` through `06_final_evaluation.ipynb` in the order listed above. The processed arrays must be generated before running the notebooks that depend on them.

The notebooks contain the experiment workflow and saved outputs. The final model and experiment results are exported to the `models/` and `results/` directories.


## Results

The baseline Logistic Regression result is recorded in [`results/baseline.json`](results/baseline.json). The following table summarizes the final test results recorded in Notebook 06:

| Model configuration | Test macro F1 | Training time |
|---|---:|---:|
| MLP (42 features) | 0.9964 | 2.51 s |
| SVM (42 features) | 0.9968 | 0.62 s |
| Random Forest (42 features) | 0.9962 | 1.83 s |
| Logistic Regression (52 features) | 0.9964 | 0.18 s |
| Logistic Regression (42 features) | 0.9964 | 0.34 s |

The MLP was selected before final testing based on validation performance and its tuned configuration. The test results are reported for final evaluation and comparison; they were not used to change the model-selection decision.

The selected MLP configuration uses 42 features, one hidden layer with 100 neurons, `alpha=0.001`, and `learning_rate_init=0.01`. On the independent test split, it achieved:

- Test accuracy: **0.9964**
- Test macro F1-score: **0.9964**
- Incorrect predictions: **18 / 5,000**
- Mean single-sample inference latency: **0.20371 ms** (including feature extraction and classification, as measured in the saved Notebook 06 output)

The exported model is saved as `models/best_model.joblib`, with accompanying metadata in `models/model_metadata.json`.

These are offline landmark-classification results. Webcam-based real-time performance and Webots control results will be added after those components have been implemented and tested.

## Use of LLM Assistants

ChatGPT was used as an assistant during project development for explaining machine-learning concepts and code, reviewing implementation logic, helping interpret experiment outputs, and improving technical documentation. The team remains responsible for verifying the code, experimental results, and final project decisions and for being able to explain all project components during the defense.

## Team

| Member | GitHub | Contribution |
|---|---|---|
| Ндлову Сибусисо | `parsnipQ` | Project development and team collaboration. |
| Май Хоанг Куан | `quanmh25` | Project development, machine-learning experiments, result analysis, and documentation. |
| Басиони Абдельсалам Али Абдельсалам | `Basyony1` | Project development and team collaboration. |
| Боврджи Тамим Махер Мохаммед | `tameem12300` | Project development and team collaboration. |
| Као Ван Хиен | | |
