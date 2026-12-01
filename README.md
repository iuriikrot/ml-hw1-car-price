# Прогноз стоимости автомобилей

Домашнее задание №1 (Base) курса «Машинное обучение», магистратура «Искусственный интеллект», 2026/27.

Регрессионная модель цены автомобиля: EDA, линейные модели с регуляризацией, кодирование категориальных признаков, бизнес-метрика и Streamlit-приложение для инференса.

## Содержимое

| Файл | Назначение |
|---|---|
| `HW1_Regression_with_inference_base.ipynb` | Ноутбук с EDA, предобработкой и экспериментами |
| `model.pickle` | Обученный Pipeline: заполнение пропусков, стандартизация, OneHot и Ridge |
| `cars_train_clean.csv` | Обучающая выборка после очистки |
| `cars_sample.csv` | 20 машин из test без цены, пример входных данных для модели |
| `requirements-dev.txt` | Окружение для ноутбука |

## Воспроизведение

Python 3.12, версии зависимостей закреплены в `requirements-dev.txt`:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
```

Данные (`cars_train.csv`, `cars_test.csv`) ноутбук загружает из открытого репозитория курса [Murcha1990/MLDS_ML_2022](https://github.com/Murcha1990/MLDS_ML_2022/tree/main/Hometasks/HT1).

Ноутбук сохраняет `model.pickle`, `cars_train_clean.csv` и `cars_sample.csv`.
