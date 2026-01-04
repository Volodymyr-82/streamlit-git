import streamlit as st
import time
import pandas as pd
from models import UploadedDataSet, UploadedModel, DataShow as ds
from sklearn.metrics import classification_report


# --- ФУНКЦІЇ ДЛЯ СТОРІНОК ---

def page_upload():
    st.title("📂 Завантаження файлу")

    uploaded_file = st.file_uploader("Оберіть файл...", type=["csv", "txt"])

    if uploaded_file is not None:
        st.success(f"Файл '{uploaded_file.name}' успішно обрано!")

        if st.button("Обробити файл"):
            # Переносимо прогрес-бар сюди, щоб він показувався тільки при натисканні кнопки
            progress_bar = st.progress(0)
            status_text = st.empty()  # Місце для тексту під баром

            for i in range(100):
                time.sleep(0.01)  # Пришвидшив для комфорту
                progress_bar.progress(i + 1)
                status_text.text(f"Завантаження: {i + 10}%")

            # Завантажуємо дані в сесію
            st.session_state['data'] = UploadedDataSet.load(uploaded_file)
            st.success("Дані завантажено!")


def page_analysis():
    st.title("📊 Аналіз даних")
    if 'data' in st.session_state:
        # Створюємо копію, щоб не псувати оригінальні дані в сесії
        df = st.session_state['data'].copy()
        # Безпечне видалення непотрібної колонки
        if 'Unnamed: 0' in df.columns:
            df.drop('Unnamed: 0', axis=1, inplace=True)

        # Виклик твоїх методів з класу DataShow (ds)
        column = ds.show_data(df)
        if column:  # Якщо колонка обрана
            ds.show_graph(df, column)
    else:
        st.warning("Будь ласка, завантажте файл на сторінці 'Завантаження'.")


def page_model():
    st.title("🖥️ Прогнозування моделлю")

    if 'data' in st.session_state:
        df = st.session_state['data']

        # УВАГА: Тут має бути шлях до твоєї збереженої моделі (наприклад, model.pkl)
        # Якщо моделі ще немає, її треба створити або завантажити файл
        model_path = r"C:\Users\Volodymyr\Downloads\best_decision_tree_final.joblib"

        try:
            # 1. Завантажуємо саму модель (клас UploadedModel)
            model = UploadedModel.uploaded_model(model_path)

            # 2. Підготовка даних (X - ознаки, y - цільова змінна)
            # Припускаємо, що останній стовпець - це те, що ми передбачаємо (target)
            X = df.iloc[:, 1:-1]  # Вибираємо ознаки
            y_true = df.iloc[:, -1]  # Справжні значення

            # 3. Робимо прогноз
            pred = model.predict(X)

            # 4. Виводимо звіт
            st.subheader("Звіт про класифікацію")
            report = pd.DataFrame(classification_report(y_true, pred, output_dict=True)).transpose()
            st.dataframe(report)

        except FileNotFoundError:
            st.error(f"Файл моделі '{model_path}' не знайдено!")
    else:
        st.warning("Спочатку завантажте файл із даними!")
def corr_matrix_plot():
    st.title("📊 Аналіз даних")
    if 'data' in st.session_state:
        # Створюємо копію, щоб не псувати оригінальні дані в сесії
        df = st.session_state['data'].copy()
        # Безпечне видалення непотрібної колонки
        if 'Unnamed: 0' in df.columns:
            df.drop('Unnamed: 0', axis=1, inplace=True)
        df=ds.correlation_matrix(df, 'churn')

