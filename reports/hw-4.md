# ДЗ 4. Автоматизация ML-пайплайна

Пайплайн собран на DVC Pipeline. Все команды запускались из корня проекта в PowerShell (Windows 11, `uv`, Python 3.13, DVC 3).

## 1. Пайплайн

| Этап | Скрипт | Входы | Выходы | Параметры |
|---|---|---|---|---|
| `get_data` | `src/get_data.py` | — | `data/raw/data.csv` | — |
| `prepare` | `src/prepare.py` | `data/raw/data.csv` | `data/processed/train.csv`, `test.csv` | `prepare` |
| `train` | `src/train.py` | `data/processed/train.csv` | `models/model.pkl` | `train` |
| `evaluate` | `src/evaluate.py` | `models/model.pkl`, `data/processed/test.csv` | `metrics/metrics.json` | — |

Кроме того, каждый этап зависит от своего скрипта и от `src/common.py`. Модель — `HistGradientBoostingClassifier` (лучшая в [ДЗ 3](hw-3.md)). Все её гиперпараметры и параметры разбиения вынесены в [params.yaml](../params.yaml):

```yaml
prepare:
  test_size: 0.2
  random_state: 42

train:
  random_state: 42
  model:
    learning_rate: 0.05
    max_iter: 300
    max_depth: 4
    l2_regularization: 1.0
```

`train.py` передаёт секцию `train.model` в конструктор модели без изменений, поэтому в коде гиперпараметров нет. `metrics/metrics.json` объявлен в `dvc.yaml` как `metrics` с `cache: false`: он хранится в Git, и его можно сравнивать через `dvc metrics diff`.

### Граф

```text
> uv run dvc dag
        +----------+
        | get_data |
        +----------+
              *
              *
              *
         +---------+
         | prepare |
         +---------+
         **        **
       **            *
      *               **
+-------+               *
| train |             **
+-------+            *
         **        **
           **    **
             *  *
        +----------+
        | evaluate |
        +----------+
```

Какие артефакты передаются между этапами:

```text
> uv run dvc dag --outs
                          +-------------------+
                          | data\raw\data.csv |
                          +-------------------+
                        ****                   ****
                    ****                           ****
                  **                                   ****
+--------------------------+                               **
| data\processed\train.csv |                                *
+--------------------------+                                *
              *                                             *
              *                                             *
              *                                             *
    +------------------+                      +-------------------------+
    | models\model.pkl |                      | data\processed\test.csv |
    +------------------+                      +-------------------------+
                        ****                   ****
                            ****           ****
                                **       **
                         +----------------------+
                         | metrics\metrics.json |
                         +----------------------+
```

## 2. Первый запуск

Перед запуском удалены `data/raw`, `data/processed`, `models` и `metrics`. Флаг `-f` выполняет все этапы с нуля, включая загрузку данных с UCI:

```text
> uv run dvc repro -f
Running stage 'get_data':
> uv run python -m src.get_data
Скачано: https://archive.ics.uci.edu/static/public/697/predict+students+dropout+and+academic+success.zip -> ...\data\raw\students_dropout.zip
OK: ...\data\raw\data.csv — 4424 строк, 37 колонок

Running stage 'prepare':
> uv run python -m src.prepare
2026-12-13 21:25:05,417 | prepare | INFO | параметры: {'test_size': 0.2, 'random_state': 42}
2026-12-13 21:25:05,587 | prepare | INFO | train=(3539, 38), test=(885, 38) -> ...\data\processed

Running stage 'train':
> uv run python -m src.train
2026-12-13 21:25:10,208 | train | INFO | параметры: {'random_state': 42, 'model': {'learning_rate': 0.05, 'max_iter': 300, 'max_depth': 4, 'l2_regularization': 1.0}}
2026-12-13 21:25:12,418 | train | INFO | обучено на 3539 строках, 37 признаках
2026-12-13 21:25:12,561 | train | INFO | модель сохранена: ...\models\model.pkl

Running stage 'evaluate':
> uv run python -m src.evaluate
2026-12-13 21:25:17,230 | evaluate | INFO | метрики на test (885 строк): {'accuracy': 0.7672, 'f1_macro': 0.704, 'balanced_accuracy': 0.6969, 'f1_Dropout': 0.7624, 'f1_Enrolled': 0.4916, 'f1_Graduate': 0.8581}
```

Этапы идут в порядке графа. Метрики совпадают с run `hist_gb` из ДЗ 3, а `dvc.lock` после запуска с нуля остался прежним: хеши данных и модели воспроизводятся.

## 3. Повторный запуск без изменений

```text
> uv run dvc repro
Stage 'get_data' didn't change, skipping
Stage 'prepare' didn't change, skipping
Stage 'train' didn't change, skipping
Stage 'evaluate' didn't change, skipping
Data and pipelines are up to date.
```

Ни один этап не выполняется, модель не переобучается.

## 4. Пересчёт после изменения параметра

### Параметр модели: `train.model.max_depth` 4 → 3

DVC видит, что изменилась только секция `train`:

```text
> uv run dvc status
train:
	changed deps:
		params.yaml:
			modified:           train
```

```text
> uv run dvc repro
Stage 'get_data' didn't change, skipping
Stage 'prepare' didn't change, skipping
Running stage 'train':
> uv run python -m src.train
2026-12-13 21:26:42,037 | train | INFO | параметры: {'random_state': 42, 'model': {'learning_rate': 0.05, 'max_iter': 300, 'max_depth': 3, 'l2_regularization': 1.0}}
2026-12-13 21:26:42,872 | train | INFO | обучено на 3539 строках, 37 признаках
2026-12-13 21:26:42,951 | train | INFO | модель сохранена: ...\models\model.pkl
Updating lock file 'dvc.lock'

Running stage 'evaluate':
> uv run python -m src.evaluate
2026-12-13 21:26:46,494 | evaluate | INFO | метрики на test (885 строк): {'accuracy': 0.7605, 'f1_macro': 0.6897, 'balanced_accuracy': 0.6821, 'f1_Dropout': 0.7551, 'f1_Enrolled': 0.4567, 'f1_Graduate': 0.8571}
Updating lock file 'dvc.lock'
```

Перезапускаются только `train` и зависящий от него `evaluate`, а `get_data` и `prepare` берутся как есть. Параметр действительно влияет на обучение:

```text
> uv run dvc params diff
Path         Param                  HEAD    workspace
params.yaml  train.model.max_depth  4       3

> uv run dvc metrics diff
Path                  Metric             HEAD    workspace    Change
metrics\metrics.json  accuracy           0.7672  0.7605       -0.0067
metrics\metrics.json  balanced_accuracy  0.6969  0.6821       -0.0148
metrics\metrics.json  f1_Dropout         0.7624  0.7551       -0.0073
metrics\metrics.json  f1_Enrolled        0.4916  0.4567       -0.0349
metrics\metrics.json  f1_Graduate        0.8581  0.8571       -0.001
metrics\metrics.json  f1_macro           0.704   0.6897       -0.0143
```

Более мелкие деревья работают хуже, поэтому значение возвращено к `max_depth: 4`. Эта конфигурация уже обучалась, и DVC восстанавливает её из run-cache, не запуская обучение:

```text
> uv run dvc repro
Stage 'get_data' didn't change, skipping
Stage 'prepare' didn't change, skipping
Stage 'train' is cached - skipping run, checking out outputs
Updating lock file 'dvc.lock'

Stage 'evaluate' is cached - skipping run, checking out outputs
Updating lock file 'dvc.lock'
```

### Параметр данных: `prepare.test_size` 0.2 → 0.25

Изменение на входе пайплайна перезапускает всю цепочку после `get_data`:

```text
> uv run dvc repro
Stage 'get_data' didn't change, skipping
Running stage 'prepare':
> uv run python -m src.prepare
2026-12-13 21:27:28,863 | prepare | INFO | параметры: {'test_size': 0.25, 'random_state': 42}
2026-12-13 21:27:29,009 | prepare | INFO | train=(3318, 38), test=(1106, 38) -> ...\data\processed
Updating lock file 'dvc.lock'

Running stage 'train':
> uv run python -m src.train
2026-12-13 21:27:32,492 | train | INFO | параметры: {'random_state': 42, 'model': {'learning_rate': 0.05, 'max_iter': 300, 'max_depth': 4, 'l2_regularization': 1.0}}
2026-12-13 21:27:34,372 | train | INFO | обучено на 3318 строках, 37 признаках
2026-12-13 21:27:34,491 | train | INFO | модель сохранена: ...\models\model.pkl
Updating lock file 'dvc.lock'

Running stage 'evaluate':
> uv run python -m src.evaluate
2026-12-13 21:27:40,099 | evaluate | INFO | метрики на test (1106 строк): {'accuracy': 0.7676, 'f1_macro': 0.7041, 'balanced_accuracy': 0.6963, 'f1_Dropout': 0.7604, 'f1_Enrolled': 0.4932, 'f1_Graduate': 0.8586}
Updating lock file 'dvc.lock'
```

После возврата `test_size: 0.2` все три этапа снова восстанавливаются из кэша (`Stage '...' is cached - skipping run, checking out outputs`), а `dvc status` выдаёт `Data and pipelines are up to date`.

## 5. Обработка ошибок

Каждый этап запускается через `run_stage` из `src/common.py`. Исключение пишется одной строкой с именем этапа в консоль и в `logs/pipeline.log`, после чего процесс завершается с кодом 1. Входные файлы проверяются до начала работы: например, `train` без `train.csv` сообщит, какой этап нужно выполнить раньше.

Проверка: в `params.yaml` задан некорректный `learning_rate: -0.05`.

```text
> uv run dvc repro
Stage 'get_data' didn't change, skipping
Stage 'prepare' didn't change, skipping
Running stage 'train':
> uv run python -m src.train
2026-12-13 21:27:08,345 | train | INFO | параметры: {'random_state': 42, 'model': {'learning_rate': -0.05, 'max_iter': 300, 'max_depth': 4, 'l2_regularization': 1.0}}
2026-12-13 21:27:08,365 | train | ERROR | этап остановлен: InvalidParameterError: The 'learning_rate' parameter of HistGradientBoostingClassifier must be a float in the range (0.0, inf). Got -0.05 instead.
ERROR: failed to reproduce 'train': failed to run: uv run python -m src.train, exited with 1

> uv run dvc status
train:
	changed deps:
		params.yaml:
			modified:           train
	changed outs:
		deleted:            models\model.pkl
evaluate:
	changed deps:
		deleted:            models\model.pkl
```

`train` падает с понятной причиной, а `evaluate` не запускается: старые метрики не перезаписываются, `dvc.lock` не обновляется. После исправления параметра `dvc repro` восстанавливает модель из кэша.

## 6. Как запустить

```powershell
uv sync
uv run dvc repro            # весь пайплайн; выполняются только изменившиеся этапы
uv run dvc metrics show     # метрики последней модели
```
