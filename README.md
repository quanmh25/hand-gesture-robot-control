# Real-Time Hand Gesture Recognition for Robot Control

**Machine Learning · Computer Vision · Human–Robot Interaction**

A real-time gesture recognition system for controlling a mobile robot in a simulated obstacle course. The system extracts hand landmarks from webcam frames, classifies five static gestures using a trained machine learning model, and sends movement commands to the robot in Webots via UDP.

Developed as a team project for the Machine Learning course at ITMO University (Robotics, Track 2.2 A).

[Watch the video demonstration](https://youtu.be/GHMNYKbLHsQ) · [Technical report](docs/report.pdf) · [Presentation](docs/presentation.pdf) · [Course instructions](instructions/TASK.md) · [Русская версия](#русская-версия)

## Results at a glance

| Metric | Selected MLP classifier |
| --- | ---: |
| Test accuracy | **99.64%** |
| Test macro F1 | **0.9964** |
| Validation macro F1 | 0.9980 |
| Test samples | 5,000 |
| Incorrect test predictions | 18 |
| Mean single-sample inference latency | 0.204 ms |

These metrics describe **offline landmark classification**, not end-to-end webcam-to-robot accuracy or latency. The latency includes feature extraction and classification in the saved experiment; it excludes webcam capture, MediaPipe hand-landmark detection, UDP communication and Webots simulation.

## System architecture

```mermaid
flowchart LR
    A[Webcam RGB frames] --> B[MediaPipe hand landmarks]
    B --> C[42 x/y features]
    C --> D[Trained MLP classifier]
    D --> E[Confidence filtering and temporal smoothing]
    E --> F[UDP commands]
    F --> G[Webots mobile robot]
```

The real-time pipeline requires a confidence score of at least 0.90 and five consecutive matching frames before accepting a movement gesture. It immediately issues a stop command for low-confidence predictions, missing hands or a recognized stop gesture. The Webots controller also stops the robot when no command has been received for 0.30 seconds.

### Gesture commands

| Gesture label | Robot command |
| --- | --- |
| `like` | Move forward |
| `dislike` | Move backward |
| `one` | Turn left |
| `peace` | Turn right |
| `stop` | Stop |

## Dataset

A balanced subset of [HaGRIDv2](https://github.com/hukenovs/hagrid) is used for five gesture classes. Each sample contains 21 hand landmarks represented by 42 x/y coordinates. The original train/validation/test split structure is preserved.

| Split | Samples per class | Total |
| --- | ---: | ---: |
| Training | 5,000 | 25,000 |
| Validation | 1,000 | 5,000 |
| Test | 1,000 | 5,000 |
| **Total** | | **35,000** |

The processed dataset is generated locally and is not included in the repository. See [data preparation documentation](data/README.md) for details.

## Machine learning experiments

The project compares classical machine learning models and an MLP, including baseline development, feature engineering, hyperparameter tuning and final evaluation.

| Model | Features | Validation macro F1 | Test macro F1 |
| --- | ---: | ---: | ---: |
| MLP (selected) | 42 | **0.9980** | 0.9964 |
| SVM | 42 | 0.9978 | **0.9968** |
| Random Forest | 42 | 0.9974 | 0.9962 |
| Logistic Regression | 52 | 0.9972 | 0.9964 |
| Logistic Regression | 42 | 0.9968 | 0.9964 |

The MLP was selected based on validation performance before evaluating the independent test set. The final model was not reselected based on the test scores.

Selected configuration:

- Input: 42 landmark features
- Hidden layer: 100 neurons
- Regularization parameter: `alpha = 0.001`
- Initial learning rate: `0.01`
- Final training samples: 30,000 (training + validation)

Full experiment outputs are available in [results/](results/), including the [model comparison](results/model_comparison.csv), [hyperparameter search](results/grid_search_results.csv), [final evaluation](results/final_results.csv) and [inference latency measurements](results/inference_latency.csv).

## Repository structure

```text
hand-gesture-robot-control/
├── configs/                      # Reserved for experiment configuration
├── data/
│   └── README.md                 # Dataset setup and preparation
├── docs/
│   ├── report.pdf                # Technical report
│   └── presentation.pdf         # Project slides
├── instructions/
│   ├── TASK.md                   # Original course assignment
│   └── HOWTO.md                  # Original course instructions
├── models/
│   ├── best_model.joblib          # Trained MLP classifier
│   ├── hand_landmarker.task      # MediaPipe hand landmark model
│   └── model_metadata.json
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_baseline.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_model_comparison.ipynb
│   ├── 05_hyperparameter_tuning.ipynb
│   └── 06_final_evaluation.ipynb
├── resources/                    # Reserved for supporting resources
├── results/                      # Experiment metrics and tables
├── simulation/
│   ├── controllers/gesture_robot/
│   ├── protos/
│   └── worlds/obstacle_course.wbt
├── src/                          # Data, features and real-time inference
├── tests/
├── .gitignore
├── README.md
├── TEAM.md
└── requirements.txt
```

## Getting started

### 1. Installation

Clone the repository and install the declared Python dependencies:

```bash
git clone https://github.com/quanmh25/hand-gesture-robot-control.git
cd hand-gesture-robot-control
python -m pip install -r requirements.txt
```

Python 3.13 was used in the original development environment. To run the simulation, install Webots (the included world uses the R2025a format) and ensure a webcam is available.

### 2. Run the real-time robot demonstration

1. Open `simulation/worlds/obstacle_course.wbt` in Webots and start the simulation.
2. From the repository root, run:

```bash
python src/realtime_gesture.py
```

The webcam window displays the hand landmarks, predicted gesture, confidence, selected command, FPS and consecutive stable-frame count. Press **Q** in the webcam window to exit.

UDP communication uses `127.0.0.1:47832`; run both components on the same computer. In the Webots simulation, press **K** to switch to keyboard mode (arrow keys and space), or **G** to return to gesture mode.

To check the webcam independently:

```bash
python tests/test_webcam.py
```

### 3. Reproduce the ML experiments

Download and prepare the dataset before running the notebooks:

```bash
python src/download_data.py
python src/inspect_annotations.py
python src/prepare_data.py
python src/validate_data.py
```

By default, the annotation archive is stored outside the repository at `../hagrid_data/ann.zip`. An existing archive can be supplied explicitly:

```bash
python src/prepare_data.py --zip "C:/path/to/ann.zip"
```

Run the notebooks in order:

| Notebook | Purpose |
| --- | --- |
| 01 | Exploratory data analysis |
| 02 | Logistic Regression baseline |
| 03 | Feature engineering |
| 04 | Model comparison |
| 05 | Hyperparameter tuning |
| 06 | Final test evaluation and model export |

## Technologies

Python · NumPy · pandas · scikit-learn · MediaPipe · OpenCV · joblib · Webots · UDP

## Team and acknowledgements

This is a collaborative ITMO University course project, originally registered as **Multilingual — Track 2.2 A**.

| Team member | GitHub | Contribution |
| --- | --- | --- |
| Ндлову Сибусисо | [parsnipQ](https://github.com/parsnipQ) | ML model comparison, performance analysis and result evaluation |
| Май Хоанг Куан | [quanmh25](https://github.com/quanmh25) | Hyperparameter tuning, final model evaluation, result analysis, real-time gesture recognition and Webots integration |
| Басиони Абдельсалам Али Абдельсалам | [Basyony1](https://github.com/Basyony1) | Exploratory data analysis, distribution study, visualization and dataset analysis |
| Боврджи Тамим Махер Мохаммед | [tameem12300](https://github.com/tameem12300) | Data preprocessing, feature engineering and extraction, and preparation of training data |
| Као Ван Хиен | [CaoVanHien](https://github.com/CaoVanHien) | Initial exploration of dataset structure and quality, and development of the Webots mobile robot simulation environment |

See [TEAM.md](TEAM.md) for the original project registration and team information, and [TASK.md](instructions/TASK.md) and [HOWTO.md](instructions/HOWTO.md) for the course requirements and instructions. Dataset credit goes to HaGRIDv2; hand-landmark inference uses MediaPipe.

ChatGPT assisted with explanations, code review, interpretation of experiment outputs and technical documentation. The team remains responsible for verifying the implementation and results.

---

## Русская версия

### Распознавание жестов рук в реальном времени для управления роботом

Проект разработан в рамках курса машинного обучения Университета ИТМО (направление «Робототехника», вариант 2.2 A). Система распознаёт пять статических жестов руки с веб-камеры и передаёт команды мобильному роботу в среде Webots по протоколу UDP.

[Видеодемонстрация](https://youtu.be/GHMNYKbLHsQ) · [Отчёт](docs/report.pdf) · [Презентация](docs/presentation.pdf) · [Задание](instructions/TASK.md)

### Метод и результаты

Используется подвыборка HaGRIDv2 из 35 000 образцов. Каждый образец содержит 42 числовых признака (21 ключевая точка кисти × 2 координаты). Сравнивались логистическая регрессия, SVM, случайный лес и MLP. Итоговая модель MLP выбрана на валидационной выборке до оценки на тестовой.

- Accuracy на тестовой выборке: **99,64%**.
- F1-macro на тестовой выборке: **0,9964**.
- 18 неверных предсказаний из 5 000.
- Средняя задержка обработки одного набора признаков: 0,204 мс.

Приведённые метрики относятся к офлайн-классификации ключевых точек, а не к полной системе с веб-камерой и симулятором. Результаты экспериментов находятся в каталоге [results/](results/).

### Запуск

Установите зависимости из `requirements.txt`, откройте мир `simulation/worlds/obstacle_course.wbt` в Webots и запустите из корня репозитория:

```bash
python src/realtime_gesture.py
```

Для воспроизведения экспериментов подготовьте данные согласно [data/README.md](data/README.md) и выполните ноутбуки 01–06. Полный порядок установки, подготовки данных и запуска приведён в англоязычной части выше.

### Команда

Проект выполнен командой **Multilingual**.

| Участник | GitHub | Вклад |
| --- | --- | --- |
| Ндлову Сибусисо | [parsnipQ](https://github.com/parsnipQ) | Сравнение моделей машинного обучения, анализ их производительности и оценка результатов. |
| Май Хоанг Куан | [quanmh25](https://github.com/quanmh25) | Настройка гиперпараметров, финальная оценка моделей, анализ результатов, разработка системы распознавания жестов в реальном времени и интеграция с Webots. |
| Басиони Абдельсалам Али Абдельсалам | [Basyony1](https://github.com/Basyony1) | Исследовательский анализ данных, изучение распределений, визуализация и анализ характеристик датасета. |
| Боврджи Тамим Махер Мохаммед | [tameem12300](https://github.com/tameem12300) | Предварительная обработка данных, разработка и извлечение признаков, подготовка данных для обучения моделей. |
| Као Ван Хиен | [CaoVanHien](https://github.com/CaoVanHien) | Первоначальное исследование структуры и качества данных, создание симуляционной среды мобильного робота в Webots. |

Исходная регистрация команды находится в [TEAM.md](TEAM.md), а документы курса — в каталоге [instructions/](instructions/).

ChatGPT использовался для помощи в изучении материала, проверке логики кода, интерпретации результатов и улучшении документации. Ответственность за проверку кода и результатов остаётся за командой.
