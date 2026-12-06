"""Сравнение baseline и двух изменений модели с трекингом в MLflow."""

import hashlib
import subprocess
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TRAIN_PATH = PROCESSED_DIR / "train.csv"
TEST_PATH = PROCESSED_DIR / "test.csv"

TARGET = "Target"
CLASSES = ["Dropout", "Enrolled", "Graduate"]
RANDOM_STATE = 42
CV_FOLDS = 5
DATA_VERSION = "data-v2"
EXPERIMENT_NAME = "students-dropout"
TRACKING_URI = f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
# MLflow сохраняет sklearn-модели через skops; деревья HistGradientBoosting
# skops по умолчанию не считает безопасными, а модель обучена нами самими
SKOPS_TRUSTED_TYPES = [
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
]


def load_split() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    for path in (TRAIN_PATH, TEST_PATH):
        if not path.exists():
            raise FileNotFoundError(
                f"Нет файла {path}. Сначала запустите: uv run dvc repro"
            )
    train_df = pd.read_csv(TRAIN_PATH, sep=";")
    test_df = pd.read_csv(TEST_PATH, sep=";")

    # float, чтобы MLflow не ругался на целочисленные колонки в сигнатуре модели
    x_train = train_df.drop(columns=TARGET).astype("float64")
    x_test = test_df.drop(columns=TARGET).astype("float64")
    return x_train, x_test, train_df[TARGET], test_df[TARGET]


def file_md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def git(*args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        capture_output=True,
        text=True,
        check=True,
        cwd=PROJECT_ROOT,
    )
    return result.stdout.strip()


def build_experiments() -> list[dict]:
    logreg_params = {"C": 1.0, "max_iter": 1000}
    hgb_params = {
        "learning_rate": 0.05,
        "max_iter": 300,
        "max_depth": 4,
        "l2_regularization": 1.0,
    }

    return [
        {
            "run_name": "baseline",
            "description": "StandardScaler + LogisticRegression, как в train.py",
            "params": {
                "model_type": "LogisticRegression",
                "class_weight": "None",
                **logreg_params,
            },
            "model": make_pipeline(
                StandardScaler(),
                LogisticRegression(**logreg_params, random_state=RANDOM_STATE),
            ),
        },
        {
            "run_name": "logreg_balanced",
            "description": "baseline + class_weight=balanced (дисбаланс классов)",
            "params": {
                "model_type": "LogisticRegression",
                "class_weight": "balanced",
                **logreg_params,
            },
            "model": make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    **logreg_params,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        },
        {
            "run_name": "hist_gb",
            "description": "HistGradientBoosting: нелинейная модель вместо LogReg",
            "params": {"model_type": "HistGradientBoostingClassifier", **hgb_params},
            "model": HistGradientBoostingClassifier(
                **hgb_params, random_state=RANDOM_STATE
            ),
        },
    ]


def evaluate(y_true: pd.Series, y_pred) -> dict[str, float]:
    metrics = {
        "test_accuracy": accuracy_score(y_true, y_pred),
        "test_f1_macro": f1_score(y_true, y_pred, average="macro"),
        "test_balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
    }
    per_class = f1_score(y_true, y_pred, labels=CLASSES, average=None)
    for label, value in zip(CLASSES, per_class, strict=True):
        metrics[f"test_f1_{label}"] = value
    return {name: float(value) for name, value in metrics.items()}


def cross_validate_f1(model, x: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(model, x, y, scoring="f1_macro", cv=cv)
    return {
        "cv_f1_macro_mean": float(scores.mean()),
        "cv_f1_macro_std": float(scores.std()),
    }


def run_experiment(exp, x_train, x_test, y_train, y_test, common_tags) -> dict:
    model = exp["model"]
    with mlflow.start_run(run_name=exp["run_name"]):
        mlflow.set_tags({**common_tags, "description": exp["description"]})
        mlflow.log_params(
            {
                **exp["params"],
                "random_state": RANDOM_STATE,
                "cv_folds": CV_FOLDS,
                "n_train": len(x_train),
                "n_test": len(x_test),
                "n_features": x_train.shape[1],
            }
        )

        metrics = cross_validate_f1(model, x_train, y_train)
        model.fit(x_train, y_train)
        metrics |= evaluate(y_test, model.predict(x_test))
        mlflow.log_metrics(metrics)

        mlflow.sklearn.log_model(
            model,
            name="model",
            input_example=x_train.head(5),
            skops_trusted_types=SKOPS_TRUSTED_TYPES,
        )
    return metrics


def main() -> None:
    x_train, x_test, y_train, y_test = load_split()

    common_tags = {
        "data_version": DATA_VERSION,
        "data_md5_train": file_md5(TRAIN_PATH),
        "data_md5_test": file_md5(TEST_PATH),
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": str(bool(git("status", "--porcelain"))),
    }
    if common_tags["git_dirty"] == "True":
        print("Внимание: есть незакоммиченные изменения, git_commit может не совпадать")

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    print(f"{'run':<16} {'cv_f1_macro':>12} {'test_f1_macro':>14} {'test_acc':>9}")
    for exp in build_experiments():
        m = run_experiment(exp, x_train, x_test, y_train, y_test, common_tags)
        print(
            f"{exp['run_name']:<16} {m['cv_f1_macro_mean']:>12.4f} "
            f"{m['test_f1_macro']:>14.4f} {m['test_accuracy']:>9.4f}"
        )
    print("Просмотр: uv run mlflow ui --backend-store-uri sqlite:///mlflow.db")


if __name__ == "__main__":
    main()
