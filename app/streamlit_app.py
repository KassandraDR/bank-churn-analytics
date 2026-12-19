
from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "customer_churn_features.csv"
MODEL_PATH = ROOT / "models" / "best_model.joblib"
REPORTS_DIR = ROOT / "reports"

st.set_page_config(
    page_title="Анализ клиентского оттока",
    page_icon="📊",
    layout="wide"
)

st.title("Аналитический инструмент выявления клиентских сегментов")
st.caption("Исследование текущих статусных групп клиентов банка")

if not DATA_PATH.exists():
    st.error("Не найден файл data/customer_churn_features.csv")
    st.stop()

df = pd.read_csv(DATA_PATH)

if "churn" not in df.columns:
    st.error("В датасете отсутствует столбец churn")
    st.stop()

df["churn"] = df["churn"].astype(int)

st.sidebar.title("Навигация")
page = st.sidebar.radio(
    "Выберите раздел",
    [
        "Главная",
        "Анализ сегментов",
        "Факторы риска",
        "Результаты моделей",
        "Аналитический отчёт"
    ]
)

if page == "Главная":
    st.header("Общая информация о клиентах")

    total = len(df)
    churn_count = int(df["churn"].sum())
    churn_rate = df["churn"].mean() * 100

    c1, c2, c3 = st.columns(3)
    c1.metric("Всего клиентов", f"{total:,}".replace(",", " "))
    c2.metric("Клиенты со статусом churn", f"{churn_count:,}".replace(",", " "))
    c3.metric("Доля churn", f"{churn_rate:.2f}%")

    st.subheader("Распределение целевого признака")
    counts = df["churn"].value_counts().rename(
        index={0: "Активные", 1: "Неактивные / закрытые"}
    )
    st.bar_chart(counts)

    st.subheader("Первые строки датасета")
    st.dataframe(df.head(10), use_container_width=True)

    st.info(
        "Показатель churn отражает текущую статусную категорию клиента, "
        "а не подтверждённый уход в будущем."
    )

elif page == "Анализ сегментов":
    st.header("Анализ клиентских сегментов")

    if "age" in df.columns:
        min_age = int(df["age"].min())
        max_age = int(df["age"].max())
        age_range = st.slider(
            "Возраст клиентов",
            min_age,
            max_age,
            (min_age, max_age)
        )
        filtered = df[
            df["age"].between(age_range[0], age_range[1])
        ].copy()
    else:
        filtered = df.copy()

    if "annual_income" in filtered.columns:
        income_min = float(filtered["annual_income"].min())
        income_max = float(filtered["annual_income"].max())
        income_range = st.slider(
            "Годовой доход",
            income_min,
            income_max,
            (income_min, income_max)
        )
        filtered = filtered[
            filtered["annual_income"].between(
                income_range[0], income_range[1]
            )
        ]

    st.metric("Количество клиентов в сегменте", len(filtered))

    if len(filtered) > 0:
        segment_rate = filtered["churn"].mean() * 100
        overall_rate = df["churn"].mean() * 100

        c1, c2 = st.columns(2)
        c1.metric("Доля churn в сегменте", f"{segment_rate:.2f}%")
        c2.metric(
            "Общая доля churn",
            f"{overall_rate:.2f}%",
            delta=f"{segment_rate - overall_rate:+.2f} п.п."
        )

        st.subheader("Распределение статусов в сегменте")
        st.bar_chart(
            filtered["churn"].value_counts().rename(
                index={0: "Активные", 1: "Неактивные / закрытые"}
            )
        )
    else:
        st.warning("По выбранным фильтрам клиентов не найдено.")

elif page == "Факторы риска":
    st.header("Исследование факторов, связанных с churn")

    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    numeric_cols = [
        col for col in numeric_cols
        if col not in ["customer_id", "churn"]
    ]

    if numeric_cols:
        means = df.groupby("churn")[numeric_cols].mean().T
        means.columns = ["Активные", "Неактивные / закрытые"]
        st.subheader("Средние значения признаков")
        st.dataframe(means.round(2), use_container_width=True)

        st.subheader("Корреляция признаков с churn")
        corr = (
            df[numeric_cols + ["churn"]]
            .corr(numeric_only=True)["churn"]
            .drop("churn")
            .sort_values()
        )
        st.bar_chart(corr)

    st.info(
        "Корреляции и различия средних показывают статистические связи, "
        "но не доказывают причинное влияние на отток."
    )


elif page == "Результаты моделей":
    st.header("Результаты машинного обучения")

    comparison_path = REPORTS_DIR / "validation_model_comparison.csv"
    metrics_path = REPORTS_DIR / "test_metrics.json"
    matrix_path = REPORTS_DIR / "confusion_matrix.csv"

    if comparison_path.exists():
        st.subheader("Сравнение моделей на валидации")
        comparison = pd.read_csv(comparison_path)
        st.dataframe(comparison, use_container_width=True)

        st.subheader("Сравнение PR-AUC")
        if "model" in comparison.columns and "pr_auc" in comparison.columns:
            chart = comparison.set_index("model")[["pr_auc"]]
            st.bar_chart(chart)

    if metrics_path.exists():
        with open(metrics_path, "r", encoding="utf-8") as f:
            metrics = json.load(f)

        st.subheader("Оценка лучшей модели на тестовой выборке")
        st.write(f"Лучшая модель: **{metrics['model']}**")

        c1, c2, c3 = st.columns(3)
        c1.metric("Precision", f"{metrics['precision']:.4f}")
        c2.metric("Recall", f"{metrics['recall']:.4f}")
        c3.metric("F1", f"{metrics['f1']:.4f}")

        c4, c5, c6 = st.columns(3)
        c4.metric("ROC-AUC", f"{metrics['roc_auc']:.4f}")
        c5.metric("PR-AUC", f"{metrics['pr_auc']:.4f}")
        c6.metric("Accuracy", f"{metrics['accuracy']:.4f}")

    if matrix_path.exists():
        st.subheader("Матрица ошибок")
        matrix = pd.read_csv(matrix_path, index_col=0)

        st.table(matrix)

        fig, ax = plt.subplots()
        sns.heatmap(
            matrix,
            annot=True,
            fmt="d",
            cmap="Blues",
            ax=ax
        )
        ax.set_xlabel("Предсказанный класс")
        ax.set_ylabel("Фактический класс")
        st.pyplot(fig)
        plt.close(fig)

    if MODEL_PATH.exists():
        st.success("Файл обученной модели найден.")

    st.info(
        "Модели имеют ограниченную разделяющую способность. "
        "Результаты предназначены для исследовательского анализа."
    )


elif page == "Аналитический отчёт":
    comparison_path = REPORTS_DIR / "validation_model_comparison.csv"
    metrics_path = REPORTS_DIR / "test_metrics.json"
    matrix_path = REPORTS_DIR / "confusion_matrix.csv"

    st.header("Основные выводы")

    st.markdown("""
    **1. Данные**

    Для исследования использована выборка из 10 000 клиентов банка.

    **2. Целевой признак**

    Churn обозначает текущий статус INACTIVE или CLOSED.

    **3. Моделирование**

    Сравнивались Logistic Regression, Random Forest и Decision Tree.

    **4. Ограничения**

    Модели показали невысокую способность различать классы.
    Результаты не следует использовать для автоматического принятия
    решений о клиентах или как прогноз будущего ухода.

    **5. Практическое применение**

    Инструмент позволяет исследовать сегменты клиентов и формировать
    гипотезы для дальнейшего анализа клиентской базы.
    """)

    if metrics_path.exists():
        with open(metrics_path, "r", encoding="utf-8") as f:
            metrics = json.load(f)

        st.subheader("Итоговые показатели модели")

        c1, c2, c3 = st.columns(3)
        c1.metric("Точность (Precision)", f"{metrics['precision']:.2%}")
        c2.metric("Полнота (Recall)", f"{metrics['recall']:.2%}")
        c3.metric("F1-мера", f"{metrics['f1']:.3f}")

        c4, c5, c6 = st.columns(3)
        c4.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")
        c5.metric("PR-AUC", f"{metrics['pr_auc']:.3f}")
        c6.metric("Accuracy", f"{metrics['accuracy']:.2%}")

    if comparison_path.exists():
        st.download_button(
            "Скачать сравнение моделей",
            data=comparison_path.read_bytes(),
            file_name="validation_model_comparison.csv",
            mime="text/csv"
        )
