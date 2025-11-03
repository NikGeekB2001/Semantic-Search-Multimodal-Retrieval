#!/usr/bin/env python3
"""
Файл с упрощенным интерфейсом для мультимодального поиска изображений с использованием только CLIP.
"""

import streamlit as st
from PIL import Image
import os
from multimodal_search_clip_only import CLIPMultimodalSearchEngine

def run_clip_ui():
    """
    Запуск Streamlit веб-приложения с упрощенным UI для CLIP-версии.
    """
    # Настройка конфигурации страницы
    st.set_page_config(
        page_title="Поиск изображений (CLIP)",
        page_icon="🔍",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    # Кэширование поискового движка
    @st.cache_resource
    def get_search_engine():
        return CLIPMultimodalSearchEngine()

    search_engine = get_search_engine()

    # --- Боковая панель ---
    st.sidebar.markdown("---")
    st.sidebar.title("🔍 Поиск изображений")
    st.sidebar.markdown("Используется только модель CLIP")
    st.sidebar.markdown("---")

    # Основной контент
    st.title("Мультимодальный поиск изображений")
    st.markdown("Используйте текстовый запрос или загрузите изображение для поиска похожих изображений.")

    # Создаем вкладки
    tab1, tab2 = st.tabs(["🔍 Текстовый поиск", "🖼️ Поиск по изображению"])

    # --- Вкладка 1: Текстовый поиск ---
    with tab1:
        with st.form("search_form"):
            query_text = st.text_input(
                "Введите текстовый запрос:", 
                placeholder="Например: 'красный квадрат', 'грамота'",
                label_visibility="collapsed"
            )
            top_k = st.slider("Количество результатов для отображения", 1, 20, 5)
            submitted = st.form_submit_button("Найти", use_container_width=True)
        
        if submitted and query_text:
            with st.spinner('Выполняю поиск...'):
                results = search_engine.search(query_text, top_k=top_k)
            
            if not results:
                st.warning("По вашему запросу ничего не найдено. Попробуйте изменить формулировку.")
            else:
                st.success(f"Найдено {len(results)} релевантных изображений.")
                for i, (path, score) in enumerate(results):
                    with st.container():
                        col1, col2 = st.columns([1, 3], gap="large")
                        with col1:
                            try:
                                image = Image.open(path)
                                st.image(image, caption=f"Изображение #{i+1}", use_container_width=True)
                            except Exception as e:
                                st.error(f"Не удалось загрузить изображение: {path}")
                        
                        with col2:
                            st.subheader(f"Релевантность: {score:.2f}")
                            st.markdown(f"**Путь к файлу:** `{path}`")
                            st.markdown("**Источник:** `CLIP Text`")
                        
                        st.divider()

    # --- Вкладка 2: Поиск по изображению ---
    with tab2:
        st.markdown("Загрузите изображение, и система найдет визуально похожие изображения.")
        uploaded_file = st.file_uploader("Выберите файл изображения", type=["jpg", "jpeg", "png"])
        
        if uploaded_file:
            with st.form("image_search_form"):
                image_search_top_k = st.slider("Количество результатов", 1, 20, 5)
                submitted_image = st.form_submit_button("Найти похожие", use_container_width=True)

            if submitted_image:
                # Сохраняем временный файл
                with open("temp_search_image.jpg", "wb") as f:
                    f.write(uploaded_file.getbuffer())
                
                with st.spinner('Ищу похожие изображения...'):
                    try:
                        results = search_engine.search_by_image("temp_search_image.jpg", top_k=image_search_top_k)
                        
                        if not results:
                            st.warning("Похожих изображений не найдено.")
                        else:
                            st.success(f"Найдено {len(results)} похожих изображений.")
                            for i, (path, similarity) in enumerate(results):
                                with st.container():
                                    col1, col2 = st.columns([1, 3], gap="large")
                                    with col1:
                                        image = Image.open(path)
                                        st.image(image, caption=f"Изображение #{i+1}", use_container_width=True)
                                    with col2:
                                        st.subheader(f"Сходство: {similarity:.2f}")
                                        st.markdown(f"**Путь к файлу:** `{path}`")
                                        st.markdown("**Источник:** `CLIP Image`")
                                    st.divider()
                    except Exception as e:
                        st.error(f"Произошла ошибка при поиске: {e}")
                
                # Удаляем временный файл
                if os.path.exists("temp_search_image.jpg"):
                    os.remove("temp_search_image.jpg")

if __name__ == "__main__":
    run_clip_ui()