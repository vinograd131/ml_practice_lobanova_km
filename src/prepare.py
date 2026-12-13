"""Подготовка и разбиение датасета на обучающую и тестовую выборки."""

import logging

import pandas as pd
from sklearn.model_selection import train_test_split

from src.common import PROJECT_ROOT, TARGET, load_params, require_file, run_stage

RAW_PATH = PROJECT_ROOT / "data" / "raw" / "data.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TRAIN_PATH = PROCESSED_DIR / "train.csv"
TEST_PATH = PROCESSED_DIR / "test.csv"


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    # В исходных данных у одной колонки в конце имени стоит табуляция
    cleaned.columns = cleaned.columns.str.strip()
    cleaned["Total approved units"] = (
        cleaned["Curricular units 1st sem (approved)"]
        + cleaned["Curricular units 2nd sem (approved)"]
    )
    return cleaned


def main(log: logging.Logger) -> None:
    params = load_params("prepare")
    log.info("параметры: %s", params)

    require_file(RAW_PATH, "Сначала выполните этап get_data.")
    df = clean_data(pd.read_csv(RAW_PATH, sep=";"))

    train_df, test_df = train_test_split(
        df,
        test_size=params["test_size"],
        random_state=params["random_state"],
        stratify=df[TARGET],
    )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(TRAIN_PATH, sep=";", index=False)
    test_df.to_csv(TEST_PATH, sep=";", index=False)
    log.info("train=%s, test=%s -> %s", train_df.shape, test_df.shape, PROCESSED_DIR)


if __name__ == "__main__":
    run_stage("prepare", main)
