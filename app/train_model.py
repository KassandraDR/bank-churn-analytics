
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)


# Пути к папкам и файлам
ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "customer_churn_features.csv"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

MODELS_DIR.mkdir(exist_ok=True)
REPORTS_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42


def main():
    print("Загрузка данных...")

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Не найден файл: {DATA_PATH}\n"
            "Проверь название CSV в папке data."
        )

    df = pd.read_csv(DATA_PATH)

    if "churn" not in df.columns:
        raise ValueError("В таблице отсутствует столбец churn.")

    # Создаём признак стажа клиента
    df["registration_date"] = pd.to_datetime(
        df["registration_date"], errors="coerce"
    )

    reference_date = pd.Timestamp("2026-01-28")

    df["customer_tenure_days"] = (
        reference_date - df["registration_date"]
    ).dt.days

    # Удаляем идентификаторы и даты,
    # которые не используем как признаки модели
    drop_columns = [
        "customer_id",
        "registration_date",
        "last_transaction_date",
        "churn"
    ]

    X = df.drop(columns=drop_columns, errors="ignore")
    y = df["churn"].astype(int)

    # Определяем числовые и категориальные признаки
    numeric_features = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        exclude=["number"]
    ).columns.tolist()

    print(f"Количество клиентов: {len(df)}")
    print(f"Количество признаков: {X.shape[1]}")
    print(f"Доля churn=1: {y.mean():.2%}")

    # Разделение: 60% обучение, 20% проверка, 20% тест
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y,
        test_size=0.4,
        random_state=RANDOM_STATE,
        stratify=y
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=0.5,
        random_state=RANDOM_STATE,
        stratify=y_temp
    )

    print("\nРазмеры выборок:")
    print(f"Обучение: {len(X_train)}")
    print(f"Валидация: {len(X_val)}")
    print(f"Тест: {len(X_test)}")

    # Предобработка числовых признаков
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # Предобработка категориальных признаков
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ])

    # Используем три классические ML-модели
    models = {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),
        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced",
            max_depth=5,
            min_samples_leaf=20,
            random_state=RANDOM_STATE
        )
    }

    validation_results = []
    fitted_models = {}

    print("\nОбучение и сравнение моделей...")

    for name, model in models.items():
        pipeline = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("model", model)
        ])

        pipeline.fit(X_train, y_train)

        probabilities = pipeline.predict_proba(X_val)[:, 1]

        roc_auc = roc_auc_score(y_val, probabilities)
        pr_auc = average_precision_score(y_val, probabilities)

        validation_results.append({
            "model": name,
            "roc_auc": roc_auc,
            "pr_auc": pr_auc
        })

        fitted_models[name] = pipeline

        print(
            f"{name}: ROC-AUC={roc_auc:.4f}, "
            f"PR-AUC={pr_auc:.4f}"
        )

    validation_df = pd.DataFrame(validation_results)
    validation_df.to_csv(
        REPORTS_DIR / "validation_model_comparison.csv",
        index=False
    )

    # Выбираем модель с наибольшим PR-AUC
    best_name = validation_df.sort_values(
        "pr_auc", ascending=False
    ).iloc[0]["model"]

    best_pipeline = fitted_models[best_name]

    print(f"\nЛучшая модель по PR-AUC: {best_name}")

    # Подбираем порог классификации только на валидации
    val_probabilities = best_pipeline.predict_proba(X_val)[:, 1]

    thresholds = np.arange(0.05, 0.96, 0.01)
    threshold_results = []

    for threshold in thresholds:
        predictions = (
            val_probabilities >= threshold
        ).astype(int)

        threshold_results.append({
            "threshold": float(threshold),
            "f1": f1_score(
                y_val, predictions, zero_division=0
            ),
            "precision": precision_score(
                y_val, predictions, zero_division=0
            ),
            "recall": recall_score(
                y_val, predictions, zero_division=0
            )
        })

    threshold_df = pd.DataFrame(threshold_results)

    # При одинаковом F1 выбираем вариант с большей точностью
    best_threshold = threshold_df.sort_values(
        ["f1", "precision"],
        ascending=False
    ).iloc[0]["threshold"]

    print(f"Выбранный порог: {best_threshold:.4f}")

    threshold_df.to_csv(
        REPORTS_DIR / "threshold_selection.csv",
        index=False
    )

    # Финальное обучение на обучающей и валидационной выборках
    X_train_full = pd.concat([X_train, X_val])
    y_train_full = pd.concat([y_train, y_val])

    best_pipeline.fit(X_train_full, y_train_full)

    # Финальная оценка на тесте
    test_probabilities = best_pipeline.predict_proba(X_test)[:, 1]

    test_predictions = (
        test_probabilities >= best_threshold
    ).astype(int)

    test_metrics = {
        "model": best_name,
        "threshold": float(best_threshold),
        "accuracy": float(
            accuracy_score(y_test, test_predictions)
        ),
        "precision": float(
            precision_score(y_test, test_predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y_test, test_predictions, zero_division=0)
        ),
        "f1": float(
            f1_score(y_test, test_predictions, zero_division=0)
        ),
        "roc_auc": float(
            roc_auc_score(y_test, test_probabilities)
        ),
        "pr_auc": float(
            average_precision_score(y_test, test_probabilities)
        )
    }

    print("\nРезультаты на тестовой выборке:")
    for metric, value in test_metrics.items():
        print(f"{metric}: {value}")

    # Сохраняем модель и результаты
    joblib.dump(
        best_pipeline,
        MODELS_DIR / "best_model.joblib"
    )

    with open(
        REPORTS_DIR / "test_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            test_metrics,
            file,
            ensure_ascii=False,
            indent=4
        )

    cm = confusion_matrix(y_test, test_predictions)

    pd.DataFrame(
        cm,
        index=["Факт: 0", "Факт: 1"],
        columns=["Прогноз: 0", "Прогноз: 1"]
    ).to_csv(REPORTS_DIR / "confusion_matrix.csv")

    pd.DataFrame({
        "actual_churn": y_test.values,
        "predicted_churn": test_predictions,
        "churn_probability": test_probabilities
    }).to_csv(
        REPORTS_DIR / "test_predictions.csv",
        index=False
    )

    print("\nГотово! Модель и отчёты сохранены.")
    print("Папка models: best_model.joblib")
    print("Папка reports: результаты оценки")


if __name__ == "__main__":
    main()
