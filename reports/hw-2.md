# ДЗ 2. Версионирование данных

Описание датасета (источник, признаки, целевая переменная `Target` и схема данных) приведено в [data/README.md](../data/README.md).

Все команды запускались из корня проекта в PowerShell (Windows 11, `uv`, Python 3.13).

## 1. DVC-пайплайн, DAG и статус

В `dvc.yaml` настроены два связанных этапа:
- `get_data` (`src/get_data.py`) — загрузка архива с UCI, распаковка и валидация `data/raw/data.csv` (4424 × 37);
- `prepare` (`src/prepare.py`) — очистка имён колонок, генерация признаков и стратифицированное разбиение на `data/processed/train.csv` и `data/processed/test.csv`.

```powershell
uv run dvc dag
uv run dvc status
uv run dvc status -c
```

![DVC DAG и статус](images/hw2_dag_status.png)

## 2. DVC remote без секретов

В качестве удалённого хранилища настроен Google Диск (`gdrive_remote`). В отслеживаемом Git-ом файле `.dvc/config` хранится только адрес папки `gdrive://...`, а OAuth-ключи (`gdrive_client_id`, `gdrive_client_secret`) вынесены с флагом `--local` в `.dvc/config.local` (в `.gitignore`).

```powershell
uv run dvc remote list
Get-Content .dvc\config
```

![DVC remote и конфиг без секретов](images/hw2_remote.png)

## 3. Версии данных `data-v1` и `data-v2` и их восстановление

Зафиксированы две воспроизводимые версии данных с Git-тегами:
- `data-v1` — базовая очистка имён колонок и сплит `train`/`test` (37 колонок);
- `data-v2` — добавлен признак `Total approved units` (сумма сданных дисциплин за 1-й и 2-й семестры, 38 колонок).

```powershell
git checkout data-v1; uv run dvc checkout
git checkout data-v2; uv run dvc checkout
git checkout main; uv run dvc checkout
```

![Переключение и восстановление data-v1 и data-v2](images/hw2_versions.png)

## 4. Восстановление отсутствующих данных через remote (`dvc pull`)

После удаления локальных данных (`data/raw`, `data/processed`) и локального кэша (`.dvc/cache`) команда `dvc pull` восстанавливает все 3 файла напрямую из `gdrive_remote`:

```powershell
Remove-Item -Recurse -Force data\raw, data\processed, .dvc\cache
uv run dvc pull
uv run dvc status -c
```

![Восстановление данных через dvc pull](images/hw2_pull.png)

## 5. Воспроизводимость с нуля (`dvc repro`)

После удаления `data/raw` и `data/processed` запуск `dvc repro -f` полностью воспроизводит исходный и подготовленный датасеты с нуля без ручного копирования файлов:

```powershell
Remove-Item -Recurse -Force data\raw, data\processed
uv run dvc repro -f
```

![Воспроизведение пайплайна с нуля](images/hw2_repro.png)
