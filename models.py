import pandas as pd
import joblib
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

class UploadedModel:
    # Ми залишаємо staticmethod, бо він не залежить ні від об'єкта, ні від класу
    @classmethod
    def uploaded_model(cls, path: str):
        return joblib.load(path)

class UploadedDataSet(UploadedModel):
    # Тепер це @classmethod. Він приймає 'cls' (сам клас)
    @classmethod
    def load(cls, path: str):
        # Ми просто завантажуємо дані за переданим шляхом
        df = pd.read_csv(path)
        return df

class DataShow(UploadedDataSet):
    @staticmethod
    def show_data(df: pd.DataFrame):
        st.write("### Дані:")
        st.dataframe(df.head(), width='content')
        # Цей метод просто малює інтерфейс, йому не потрібні дані класу
        column = st.selectbox('Виберіть колонку для аналізу:', df.columns)
        st.write("### Статистика:")
        st.write(df[column].describe())
        return column

    @staticmethod
    def show_graph(df: pd.DataFrame, column: str):
        # Малюємо графік
        fig, ax = plt.subplots()
        sns.histplot(df[column], bins=100, ax=ax)
        st.pyplot(fig)

    @staticmethod
    def correlation_matrix(df: pd.DataFrame, target_column: str):
        # 1. Відбираємо лише числові колонки, бо кореляція рахується тільки для них
        numeric_df = df.select_dtypes(include=[np.number])

        # 2. Рахуємо матрицю кореляції
        df_corr = numeric_df.corr()

        # 3. Вибираємо кореляцію всіх ознак саме з нашою цільовою змінною (target_column)
        # Сортуємо для кращої візуалізації (від найбільшої кореляції до найменшої)
        corr_series = df_corr[target_column].sort_values(ascending=False)

        # 4. Видаляємо цільову змінну саму з себе, щоб не бачити стовпчик "1.0"
        corr_series = corr_series.drop(target_column)

        # 5. Створення графіку
        fig, ax = plt.subplots(figsize=(10, 6))  # Трохи збільшимо розмір для зручності
        sns.barplot(x=corr_series.index, y=corr_series.values, ax=ax, palette='coolwarm')

        # Налаштування вигляду
        ax.set_title(f"Кореляція ознак із колонкою: {target_column}")
        plt.xticks(rotation=45)  # Нахиляємо назви, щоб вони не накладалися
        plt.tight_layout()  # Автоматично підганяємо відступи

        # 6. Відображення в Streamlit
        st.pyplot(fig)




