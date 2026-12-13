"""Общие пути, загрузка параметров и логирование этапов пайплайна."""

import logging
import sys
from collections.abc import Callable
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PARAMS_PATH = PROJECT_ROOT / "params.yaml"
LOG_PATH = PROJECT_ROOT / "logs" / "pipeline.log"

TARGET = "Target"


def load_params(section: str) -> dict:
    with PARAMS_PATH.open(encoding="utf-8") as f:
        params = yaml.safe_load(f) or {}
    if section not in params:
        raise KeyError(f"В {PARAMS_PATH.name} нет секции {section!r}")
    return params[section]


def require_file(path: Path, hint: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Нет файла {path}. {hint}")


def run_stage(name: str, main: Callable[[logging.Logger], None]) -> None:
    """Запускает этап; при ошибке пишет её в лог и выходит с кодом 1."""
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(LOG_PATH, encoding="utf-8"),
        ],
    )
    log = logging.getLogger(name)
    try:
        main(log)
    except Exception as exc:
        log.error("этап остановлен: %s: %s", type(exc).__name__, exc)
        sys.exit(1)
