#!/usr/bin/env python3
"""
Файл для запуска упрощенного интерфейса мультимодального поиска изображений с использованием только CLIP.
"""

import streamlit as st
st.set_page_config(
    page_title="Поиск изображений (CLIP)",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Запуск упрощенного интерфейса
from clip_ui import run_clip_ui

if __name__ == "__main__":
    run_clip_ui()