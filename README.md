# Прогноз отчисления студентов

Учебный воспроизводимый ML-проект. По демографическим, социально-экономическим и
академическим признакам студента модель предсказывает исход обучения: отчислится
(`Dropout`), продолжит учиться (`Enrolled`) или выпустится (`Graduate`).

Модель: `StandardScaler` + `LogisticRegression` (scikit-learn), для сравнения
используется baseline `DummyClassifier`, который всегда предсказывает самый частый класс.

## Данные

- **Датасет:** Predict Students' Dropout and Academic Success
- **Источник:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success),
  DOI [10.24432/C5MC89](https://doi.org/10.24432/C5MC89)
- **Лицензия:** [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)
- **Описание:** 4 424 студента, 36 признаков, целевая колонка `Target` с тремя
  классами. Пропусков нет. Классы несбалансированы: Graduate ≈ 50 %,
  Dropout ≈ 32 %, Enrolled ≈ 18 %.

**Токены и регистрация для загрузки не нужны.** Подробное описание признаков и схемы данных см. в [data/README.md](data/README.md).

## Установка

Нужен [uv](https://docs.astral.sh/uv/getting-started/installation/). Подходящую
версию Python (3.13+) uv скачает сам, если её нет в системе.

```powershell
git clone https://github.com/vinograd131/ml_practice_lobanova_km.git
cd ml_practice_lobanova_km
uv sync
```

`uv sync` создаёт виртуальное окружение `.venv` и ставит точные версии всех
зависимостей из `uv.lock`, включая dev-инструменты ruff, pre-commit.

## Загрузка данных

```powershell
uv run python -m src.get_data
```

Скрипт:

1. скачивает zip-архив датасета с UCI в `data/raw/`;
2. распаковывает из него `data.csv`;
3. проверяет файл: он существует и не пустой, в нём 4 424 строки и 37 колонок,
   есть колонка `Target` ровно с тремя классами `Dropout`, `Enrolled`, `Graduate`.

Если какая-то проверка не прошла, скрипт завершается с ошибкой. Файлы данных
не хранятся в Git: они версионируются с помощью DVC (удалённое хранилище
`gdrive_remote`, теги `data-v1` и `data-v2`).

## Пайплайн данных (DVC)

В `dvc.yaml` описаны два этапа подготовки данных:

1. `get_data` (`src/get_data.py`) — загрузка и валидация `data/raw/data.csv`;
2. `prepare` (`src/prepare.py`) — очистка имён колонок, генерация признака
   `Total approved units` (в `data-v2`) и стратифицированное разбиение на
   `data/processed/train.csv` и `data/processed/test.csv`.

Воспроизвести пайплайн с нуля или подтянуть данные из remote:

```powershell
uv run dvc repro
uv run dvc pull
```

## Проверка кода

Настройки Ruff лежат в `pyproject.toml` в `[tool.ruff]`, хуки
pre-commit находятся в `.pre-commit-config.yaml`. Там базовые проверки файлов, `ruff check`
и `ruff format`.

Один раз после клонирования установите git-хук, чтобы проверки запускались
автоматически перед каждым `git commit`:

```powershell
uv run pre-commit install
```

Запустить все проверки вручную по всему проекту:

```powershell
uv run pre-commit run --all-files
```

Только линтер или только проверка форматирования:

```powershell
uv run ruff check .
uv run ruff format --check .
```

## Обучение

```powershell
uv run python -m src.train
```

Скрипт читает `data/raw/data.csv`, делит данные на train/test (80/20, со
стратификацией по классам, `random_state=42`), обучает модель и baseline и
сохраняет:

- `artifacts/model.pkl` это обученный пайплайн, сериализованный через `pickle`;
- `artifacts/metrics.json` это метрики `accuracy`, `f1_macro` на тестовой выборке
  для модели и baseline, время запуска, размеры выборок и параметры.

Артефакты пересоздаются при каждом запуске и не хранятся в Git. Если данных нет,
скрипт попросит сначала запустить `src.get_data`.

Ожидаемый результат (из-за фиксированного `random_state` он одинаков между запусками):

| Модель | accuracy | f1_macro |
|---|---|---|
| LogisticRegression | 0.768 | 0.683 |
| Baseline (most frequent) | 0.499 | 0.222 |

## Эксперименты (MLflow)

Скрипт `src/experiments.py` на подготовленных данных `data-v2`
(`data/processed/train.csv` и `test.csv`) обучает три модели и записывает их в
локальный MLflow (`mlflow.db` + `mlruns/`, в Git не хранятся):

- `baseline` — `StandardScaler` + `LogisticRegression`;
- `logreg_balanced` — то же с `class_weight="balanced"`;
- `hist_gb` — `HistGradientBoostingClassifier`.

```powershell
uv run python -m src.experiments
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

В каждом run есть параметры, метрики (5-fold CV на train и метрики на test),
модель и теги: версия данных, md5 файлов train/test и Git commit.
Описание экспериментов и выбор модели — в [reports/hw-3.md](reports/hw-3.md).

## Структура проекта

```
.
├── src/
│   ├── __init__.py
│   ├── get_data.py          # загрузка и проверка датасета
│   ├── prepare.py           # подготовка и разбиение на train/test
│   ├── train.py             # обучение и сохранение артефактов
│   └── experiments.py       # сравнение моделей с трекингом в MLflow
├── data/
│   ├── README.md            # описание источника, признаков и Target
│   ├── raw/                 # исходные данные (управляются DVC)
│   └── processed/           # подготовленные train/test (управляются DVC)
├── artifacts/               # model.pkl, metrics.json, после отработки train.py
├── reports/
│   ├── hw-1.md              # отчёт по ДЗ 1
│   ├── hw-2.md              # отчёт по ДЗ 2
│   └── hw-3.md              # отчёт по ДЗ 3
├── dvc.yaml                 # описание DVC-пайплайна (get_data -> prepare)
├── dvc.lock                 # зафиксированные хеши данных и этапов
├── pyproject.toml           # зависимости и настройки Ruff
├── uv.lock                  # зафиксированные версии зависимостей
└── .pre-commit-config.yaml  # хуки pre-commit
```
