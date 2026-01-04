import streamlit as st

from options_menu import page_model, page_upload, page_analysis, corr_matrix_plot

# --- НАВІГАЦІЯ ---

pages = {
    "Дані": [
        st.Page(page_upload, title="Завантаження", icon="📤"),
        st.Page(page_analysis, title="Візуалізація", icon="📈"),
    ],
    "ML Сервіс": [
        st.Page(corr_matrix_plot, title="Кореляція між признаками і відтоком клієнтів", icon="📉"),
        st.Page(page_model, title="Запуск моделі", icon="🖥️")
    ]
}

pg = st.navigation(pages, position="sidebar")
pg.run()