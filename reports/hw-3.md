# ДЗ 3. Трекинг экспериментов

Все команды запускались из корня проекта в PowerShell (Windows 11, `uv`, Python 3.13, MLflow 3.18).

## 1. Данные и разбиение

Используется подготовленная версия датасета `data-v2` (тег Git, см. [hw-2.md](hw-2.md)): готовые `data/processed/train.csv` и `data/processed/test.csv` из DVC-этапа `prepare`. Разбиение стратифицированное, 80/20, `random_state=42`:

| | строк | признаков |
|---|---|---|
| train | 3539 | 37 |
| test | 885 | 37 |

Все три эксперимента читают **одни и те же файлы**, разбиение внутри скрипта не делается. Чтобы это можно было проверить, в каждый run записывается md5 обоих файлов. Он совпадает с хешами в `dvc.lock`:

- `train.csv` — `1a5d0b16b8bd872fd332b11dd3fb1ac8`
- `test.csv` — `51e742ffa0ae2f3233453db4bf20f09c`

## 2. Как воспроизвести

```powershell
uv sync
uv run dvc repro                      # если data/processed ещё нет
uv run python -m src.experiments      # создаёт все три run
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

UI открывается на http://127.0.0.1:5000, эксперимент называется `students-dropout`. Хранилище MLflow локальное (`mlflow.db` и папка `mlruns/` с артефактами), в Git оно не добавляется.

Скрипт [src/experiments.py](../src/experiments.py) за один запуск обучает все модели, ничего вручную в UI делать не нужно. Для каждого run записываются:

- **параметры** — гиперпараметры модели, а также `random_state`, `cv_folds`, `n_train`, `n_test`, `n_features`;
- **метрики** — `cv_f1_macro_mean/std` (5-fold stratified CV на train) и метрики на test: `accuracy`, `f1_macro`, `balanced_accuracy`, F1 по каждому классу;
- **модель** — `mlflow.sklearn.log_model` с `input_example` и сигнатурой;
- **теги** — `data_version=data-v2`, md5 train/test, `git_commit` (хеш `HEAD`), `git_dirty` и короткое описание эксперимента.

Перед запуском код был закоммичен, поэтому у всех run `git_commit = a84e993…` и `git_dirty = False`.

## 3. Эксперименты

Основная метрика — **macro F1**: классы несбалансированы (Graduate ≈ 50 %, Dropout ≈ 32 %, Enrolled ≈ 18 %), и accuracy можно поднять, просто почти не предсказывая Enrolled. Модель выбирается по `cv_f1_macro_mean` на train, а test служит финальной проверкой.

| Run | Что изменено относительно baseline | Гипотеза |
|---|---|---|
| `baseline` | — (`StandardScaler` + `LogisticRegression`, `C=1.0`, как в `train.py`) | точка отсчёта |
| `logreg_balanced` | только `class_weight="balanced"` | baseline почти не находит Enrolled; если увеличить вес редкого класса, вырастет его F1 и macro F1 |
| `hist_gb` | модель: `HistGradientBoostingClassifier` (`learning_rate=0.05`, `max_iter=300`, `max_depth=4`, `l2_regularization=1.0`) | у логистической регрессии граница линейная; бустинг может учесть нелинейности и взаимодействия признаков (оценки × семестр, финансы × возраст) |

## 4. Результаты

| Run | CV F1 macro (mean ± std) | test F1 macro | test accuracy | test balanced acc. | F1 Dropout | F1 Enrolled | F1 Graduate |
|---|---|---|---|---|---|---|---|
| baseline | 0.676 ± 0.020 | 0.685 | **0.769** | 0.678 | **0.780** | 0.414 | **0.861** |
| logreg_balanced | 0.703 ± 0.011 | 0.693 | 0.729 | **0.705** | 0.756 | **0.499** | 0.823 |
| hist_gb | **0.708 ± 0.010** | **0.704** | 0.767 | 0.697 | 0.762 | 0.492 | 0.858 |

### Таблица runs

Все три run с основными метриками и тегами `data_version` и `git_commit`:

![Таблица runs в MLflow](images/hw3_runs.png)

### Параметры и метрики выбранного run (`hist_gb`)

![Параметры, метрики и теги run hist_gb](images/hw3_run_details.png)

### Модель в artifacts

У run `hist_gb` залогирована модель: `MLmodel`, `model.skops`, окружение (`conda.yaml`, `python_env.yaml`, `requirements.txt`) и пример входа.

![Артефакты модели hist_gb](images/hw3_model_artifacts.png)

### Сравнение экспериментов

Compare по трём run: параметры отличаются только заявленными (`class_weight` у `logreg_balanced`; тип модели и её гиперпараметры у `hist_gb`), а `n_train`, `n_test`, `n_features`, `data_version` и md5 данных у всех одинаковые.

![Сравнение runs в MLflow](images/hw3_compare.png)

## 5. Выводы

- **`class_weight="balanced"`** сработал, как и ожидалось: F1 для Enrolled вырос с 0.414 до 0.499, macro F1 на CV — с 0.676 до 0.703. Цена — accuracy падает до 0.729, а F1 для Graduate снижается до 0.823: модель чаще «перестраховывается» и относит выпускников к Enrolled.
- **HistGradientBoosting** даёт лучший macro F1 и на CV (0.708), и на test (0.704). При этом accuracy (0.767) и F1 Graduate (0.858) остаются на уровне baseline, а F1 Enrolled (0.492) почти такой же, как у balanced-логрегрессии, хотя веса классов специально не менялись.

**Выбран `hist_gb`.** У него лучшая основная метрика на CV и test, и это единственный вариант, который улучшает редкий класс, не жертвуя качеством на остальных. Относительно baseline прирост CV macro F1 составляет +0.03, это примерно 1.5 стандартных отклонения baseline по фолдам, то есть выше шума.

### Ограничения

- Разница между `hist_gb` и `logreg_balanced` маленькая: 0.708 против 0.703 на CV при std около 0.01. Статистически они **почти неразличимы**. Если важна интерпретируемость (коэффициенты признаков), `logreg_balanced` — разумная альтернатива почти без потери качества.
- Использованы одно разбиение train/test и один `random_state`. Повторный CV с разными seed или nested CV дали бы более надёжную оценку разброса.
- Гиперпараметры бустинга заданы вручную и не подбирались. Также не проверялась комбинация бустинга с весами классов, хотя она может ещё поднять F1 Enrolled.
- Test небольшой: 885 строк, из них около 160 Enrolled. Поэтому метрики по этому классу заметно колеблются от одного разбиения к другому.
- Абсолютное качество на Enrolled (F1 ≈ 0.49) остаётся низким: модель всё ещё плохо отличает «продолжает учиться» от двух других исходов. Для практического использования этого недостаточно.
- MLflow хранит runs локально, в репозиторий они не попадают. Воспроизводимость обеспечивается повторным запуском скрипта, а не общей базой runs.
