"""Оценка обученной модели на тестовой выборке."""

import json
import logging
import pickle

import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from src.common import PROJECT_ROOT, TARGET, require_file, run_stage

TEST_PATH = PROJECT_ROOT / "data" / "processed" / "test.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "model.pkl"
METRICS_PATH = PROJECT_ROOT / "metrics" / "metrics.json"


def main(log: logging.Logger) -> None:
    require_file(MODEL_PATH, "Сначала выполните этап train.")
    require_file(TEST_PATH, "Сначала выполните этап prepare.")

    with MODEL_PATH.open("rb") as f:
        model = pickle.load(f)
    df = pd.read_csv(TEST_PATH, sep=";")
    x, y = df.drop(columns=TARGET), df[TARGET]
    y_pred = model.predict(x)

    metrics = {
        "accuracy": accuracy_score(y, y_pred),
        "f1_macro": f1_score(y, y_pred, average="macro"),
        "balanced_accuracy": balanced_accuracy_score(y, y_pred),
    }
    classes = sorted(y.unique())
    per_class = f1_score(y, y_pred, labels=classes, average=None)
    metrics |= {f"f1_{c}": v for c, v in zip(classes, per_class, strict=True)}
    metrics = {k: round(float(v), 4) for k, v in metrics.items()}

    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
        f.write("\n")
    log.info("метрики на test (%d строк): %s", len(df), metrics)


if __name__ == "__main__":
    run_stage("evaluate", main)
