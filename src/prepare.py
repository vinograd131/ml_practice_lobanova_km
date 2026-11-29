"""Подготовка и разбиение датасета на обучающую и тестовую выборки."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "data.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TRAIN_PATH = PROCESSED_DIR / "train.csv"
TEST_PATH = PROCESSED_DIR / "test.csv"

TARGET = "Target"
RANDOM_STATE = 42
TEST_SIZE = 0.2


def load_raw_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Нет файла {path}. Сначала запустите этап get_data.")
    return pd.read_csv(path, sep=";")


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    # В исходных данных у одной колонки в конце имени стоит табуляция
    cleaned.columns = cleaned.columns.str.strip()
    cleaned["Total approved units"] = (
        cleaned["Curricular units 1st sem (approved)"]
        + cleaned["Curricular units 2nd sem (approved)"]
    )
    return cleaned


def main() -> None:
    df = load_raw_data(RAW_PATH)
    df = clean_data(df)

    train_df, test_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df[TARGET],
    )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(TRAIN_PATH, sep=";", index=False)
    test_df.to_csv(TEST_PATH, sep=";", index=False)

    print(f"OK: train={train_df.shape}, test={test_df.shape} -> {PROCESSED_DIR}")


if __name__ == "__main__":
    main()
