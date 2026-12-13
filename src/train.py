"""Обучение классификатора отчисления студентов на подготовленных данных."""

import logging
import pickle

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from src.common import PROJECT_ROOT, TARGET, load_params, require_file, run_stage

TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "train.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "model.pkl"


def main(log: logging.Logger) -> None:
    params = load_params("train")
    log.info("параметры: %s", params)

    require_file(TRAIN_PATH, "Сначала выполните этап prepare.")
    df = pd.read_csv(TRAIN_PATH, sep=";")
    x, y = df.drop(columns=TARGET), df[TARGET]

    model = HistGradientBoostingClassifier(
        **params["model"], random_state=params["random_state"]
    )
    model.fit(x, y)
    log.info("обучено на %d строках, %d признаках", *x.shape)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MODEL_PATH.open("wb") as f:
        pickle.dump(model, f)
    log.info("модель сохранена: %s", MODEL_PATH)


if __name__ == "__main__":
    run_stage("train", main)
