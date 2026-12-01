from pathlib import Path
import pickle

import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from matplotlib.figure import Figure

BASE = Path(__file__).parent
NUM = {
    "year": "Год выпуска",
    "km_driven": "Пробег, км",
    "mileage": "Mileage, км на литр",
    "engine": "Объём двигателя, куб. см",
    "max_power": "Мощность, bhp",
}
CAT = {
    "fuel": "Топливо",
    "seller_type": "Продавец",
    "transmission": "Коробка передач",
    "owner": "Владелец",
    "seats": "Число мест",
}


@st.cache_resource
def load_model():
    with open(BASE / "model.pickle", "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_data():
    return pd.read_csv(BASE / "cars_train_clean.csv")


def to_numbers(df):
    df = df.copy()
    for col in ["mileage", "engine", "max_power"]:
        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = pd.to_numeric(df[col].str.split().str[0], errors="coerce")
    df[["mileage", "max_power"]] = df[["mileage", "max_power"]].replace(0, np.nan)
    return df


def chart(title, size=(5, 3.5)):
    fig = Figure(figsize=size)
    ax = fig.subplots()
    ax.set_title(title)
    return fig, ax


def median(series):
    value = series.median()
    return float(value) if series.dtype.kind == "f" else int(value)


def choice(box, label, series):
    options = sorted(series.unique())
    return box.selectbox(label, options, index=options.index(series.mode()[0]))


def eda_tab(df):
    st.write(f"Обучающая выборка после очистки: {len(df)} машин.")
    left, right = st.columns(2)

    fig, ax = chart("Распределение цены")
    sns.histplot(df["selling_price"], bins=40, log_scale=True, ax=ax)
    left.pyplot(fig)

    fig, ax = chart("Корреляции Пирсона")
    sns.heatmap(df.corr(numeric_only=True), cmap="coolwarm", vmin=-1, vmax=1, annot=True, fmt=".2f",
                annot_kws={"size": 7}, ax=ax)
    right.pyplot(fig)

    num = left.selectbox("Числовой признак", list(NUM), format_func=NUM.get)
    fig, ax = chart(f"Цена и признак {num}")
    sns.scatterplot(data=df, x=num, y="selling_price", s=10, alpha=0.4, ax=ax)
    ax.set_yscale("log")
    left.pyplot(fig)

    cat = right.selectbox("Категориальный признак", list(CAT), format_func=CAT.get)
    fig, ax = chart(f"Цена по признаку {cat}")
    sns.boxplot(data=df, x=cat, y="selling_price", ax=ax)
    ax.set_yscale("log")
    ax.tick_params(axis="x", rotation=20)
    right.pyplot(fig)


def predict_tab(model, df):
    features = list(model.feature_names_in_)

    st.subheader("Одна машина")
    with st.form("car"):
        left, right = st.columns(2)
        car = {col: left.number_input(label, value=median(df[col])) for col, label in NUM.items()}
        car |= {col: choice(right, label, df[col]) for col, label in CAT.items()}
        submitted = st.form_submit_button("Предсказать")
    if submitted:
        price = model.predict(pd.DataFrame([car])[features])[0]
        if price > 0:
            st.metric("Прогноз цены", f"{price:,.0f}".replace(",", " "))
        else:
            st.warning("Модель дала неположительную цену. Для старых дешёвых машин линейная модель ошибается сильнее всего.")

    st.subheader("Прогноз по файлу")
    st.write(f"CSV с колонками {', '.join(features)}. Подойдёт и исходный файл курса с единицами измерения. "
             "Если в файле есть selling_price, приложение сравнит прогноз с ценой.")
    st.download_button("Скачать пример файла", (BASE / "cars_sample.csv").read_bytes(), "cars_sample.csv",
                       on_click="ignore")
    uploaded = st.file_uploader("CSV с машинами", type="csv")
    if uploaded is None:
        return
    batch = pd.read_csv(uploaded)
    missing = [col for col in features if col not in batch]
    if missing:
        st.error(f"В файле нет колонок: {', '.join(missing)}")
        return
    batch = to_numbers(batch)
    batch["predicted_price"] = model.predict(batch[features]).round()
    if "selling_price" in batch:
        error = (batch["predicted_price"] - batch["selling_price"]).abs() / batch["selling_price"]
        batch["error_%"] = (error * 100).round(1)
        st.metric("Прогнозов с ошибкой не больше 10%", f"{(error <= 0.1).mean():.1%}")
    st.dataframe(batch, hide_index=True)
    st.download_button("Скачать прогнозы", batch.to_csv(index=False), "predictions.csv", on_click="ignore")


def weights_tab(model, df):
    names = [name.split("__")[-1] for name in model[:-1].get_feature_names_out()]
    coef = pd.Series(model[-1].coef_, index=names).sort_values()
    left, right = st.columns([3, 2])

    fig, ax = chart("Веса Ridge-регрессии", size=(6, 6))
    ax.barh(coef.index, coef, color=["#E4572E" if w < 0 else "#2E6BE6" for w in coef])
    ax.axvline(0, color="gray", lw=1)
    left.pyplot(fig)

    base = ", ".join(f"{label.lower()} {sorted(df[col].unique())[0]}" for col, label in CAT.items())
    right.write("Числовые признаки стандартизованы, поэтому вес показывает, на сколько меняется прогноз цены, "
                "если признак вырос на одно стандартное отклонение. Вес категории показывает разницу с базовой "
                f"категорией, которую убрал OneHot. Базовые категории {base}.")
    right.dataframe(coef.sort_values(key=abs, ascending=False).round().rename("вес"))


st.set_page_config(page_title="Цена автомобиля", page_icon="🚗", layout="wide")
sns.set_theme(style="whitegrid")

if not (BASE / "model.pickle").exists():
    st.error("Нет model.pickle. Сначала выполните ноутбук.")
    st.stop()

model, df = load_model(), load_data()

st.title("Цена автомобиля")
st.caption("Ridge-регрессия на числовых и категориальных признаках. Домашнее задание 1, курс «Машинное обучение».")

eda, predict, weights = st.tabs(["Данные", "Прогноз", "Веса модели"])
with eda:
    eda_tab(df)
with predict:
    predict_tab(model, df)
with weights:
    weights_tab(model, df)
