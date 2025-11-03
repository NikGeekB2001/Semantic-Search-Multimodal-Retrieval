#!/usr/bin/env python3
"""
Модуль для мультимодального поиска изображений по текстовым запросам.
Упрощенная версия с использованием только модели CLIP.
"""

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
from pymilvus import connections, FieldSchema, CollectionSchema, DataType, Collection, utility
import numpy as np
import os
import logging

# Настройка логгирования
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class CLIPMultimodalSearchEngine:
    """
    Упрощенный класс для мультимодального поиска изображений по текстовым запросам.
    Использует только модель CLIP.
    """
    
    def __init__(self):
        """
        Инициализация поисковой системы с использованием только CLIP модели.
        """
        print("Загрузка модели CLIP...")
        self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        
        # Подключение к Milvus
        connections.connect(host='localhost', port='19530')
        
        # Создание или получение коллекции
        self.collection_name = "clip_multimodal_images"
        self._setup_collection()
    
    def _setup_collection(self):
        """Настройка коллекции Milvus"""
        # Проверяем, существует ли коллекция
        if utility.has_collection(self.collection_name):
            self.collection = Collection(self.collection_name)
        else:
            # Определяем схему коллекции
            fields = [
                FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
                FieldSchema(name="image_path", dtype=DataType.VARCHAR, max_length=500),
                FieldSchema(name="clip_image_embedding", dtype=DataType.FLOAT_VECTOR, dim=512),  # Вектор изображения CLIP
                FieldSchema(name="clip_text_embedding", dtype=DataType.FLOAT_VECTOR, dim=512),   # Вектор текста CLIP
            ]
            
            schema = CollectionSchema(fields, description="CLIP multimodal image search")
            self.collection = Collection(self.collection_name, schema)
        
        # Создаем HNSW индексы
        hnsw_index_params = {
            "metric_type": "IP",
            "index_type": "HNSW",
            "params": {"M": 16, "efConstruction": 128}
        }
        
        # Удаляем существующие индексы если они есть
        try:
            self.collection.drop_index(index_name="clip_image_embedding")
        except:
            pass
            
        try:
            self.collection.drop_index(index_name="clip_text_embedding")
        except:
            pass
        
        # Создаем новые индексы
        self.collection.create_index("clip_image_embedding", hnsw_index_params, index_name="clip_image_embedding")
        self.collection.create_index("clip_text_embedding", hnsw_index_params, index_name="clip_text_embedding")
        
        print(f"Создан HNSW индекс clip_image_embedding с метрикой IP")
        print(f"Создан HNSW индекс clip_text_embedding с метрикой IP")
        
        self.collection.load()
        print("Коллекция загружена")

    def preprocess_image(self, image_path):
        """
        Предобработка изображения для модели CLIP.
        
        Args:
            image_path (str): Путь к изображению
            
        Returns:
            PIL.Image: Предобработанное изображение
        """
        image = Image.open(image_path).convert('RGB')
        return image

    def get_clip_image_embedding(self, image):
        """
        Получение эмбеддинга изображения с помощью CLIP.
        
        Args:
            image (PIL.Image): Изображение
            
        Returns:
            np.array: Эмбеддинг изображения
        """
        inputs = self.clip_processor(images=image, return_tensors="pt", padding=True)
        image_features = self.clip_model.get_image_features(**inputs)
        return image_features.cpu().detach().numpy().flatten()
    
    def get_clip_text_embedding(self, text):
        """
        Получение текстового эмбеддинга с помощью CLIP.
        
        Args:
            text (str): Текст
            
        Returns:
            np.array: Текстовый эмбеддинг
        """
        inputs = self.clip_processor(text=text, return_tensors="pt", padding=True)
        text_features = self.clip_model.get_text_features(**inputs)
        return text_features.cpu().detach().numpy().flatten()

    def add_image(self, image_path):
        """
        Добавление изображения в коллекцию Milvus.
        
        Args:
            image_path (str): Путь к изображению
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Изображение не найдено: {image_path}")
        
        # Предобработка изображения
        image = self.preprocess_image(image_path)
        
        # Получение эмбеддингов
        clip_image_embedding = self.get_clip_image_embedding(image)
        
        # Для текстового эмбеддинга используем имя файла
        filename = os.path.basename(image_path)
        clip_text_embedding = self.get_clip_text_embedding(filename)
        
        # Вставка в Milvus
        data = [
            [image_path],
            [clip_image_embedding.tolist()],
            [clip_text_embedding.tolist()],
        ]
        
        self.collection.insert(data)
        self.collection.flush()
    
    def search(self, query_text, top_k=5):
        """
        Поиск изображений по текстовому запросу.
        
        Args:
            query_text (str): Текстовый запрос
            top_k (int): Количество результатов для возврата
            
        Returns:
            list: Список кортежей (путь_к_изображению, сходство)
        """
        logger.info(f"Выполняется поиск по запросу: '{query_text}'")
        
        # Получаем эмбеддинг для запроса
        clip_text_embedding = self.get_clip_text_embedding(query_text)
        
        # Поиск в Milvus для CLIP текстового эмбеддинга
        search_params = {
            "metric_type": "IP",
            "params": {"nprobe": 10}
        }
        
        clip_results = self.collection.search(
            data=[clip_text_embedding.tolist()],
            anns_field="clip_text_embedding",
            param=search_params,
            limit=top_k,
            output_fields=["image_path"]
        )
        
        # Обработка результатов
        search_results = []
        for hits in clip_results:
            for hit in hits:
                search_results.append((hit.entity.get("image_path"), hit.distance))
        
        return search_results

    def search_by_image(self, image_path, top_k=5):
        """
        Поиск изображений по образцу изображения.
        
        Args:
            image_path (str): Путь к изображению-запросу
            top_k (int): Количество результатов
            
        Returns:
            list: Список кортежей (путь к изображению, сходство)
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Изображение не найдено: {image_path}")
        
        # Предобработка изображения
        image = self.preprocess_image(image_path)
        
        # Получение эмбеддинга изображения с помощью CLIP
        clip_image_embedding = self.get_clip_image_embedding(image)
        
        # Поиск в Milvus
        self.collection.load()
        search_params = {
            "metric_type": "IP",
            "params": {"nprobe": 10}
        }
        
        results = self.collection.search(
            data=[clip_image_embedding.tolist()],
            anns_field="clip_image_embedding",
            param=search_params,
            limit=top_k,
            output_fields=["image_path"]
        )
        
        # Обработка результатов
        search_results = []
        for hits in results:
            for hit in hits:
                search_results.append((hit.entity.get("image_path"), hit.distance))
        
        return search_results

def index_dataset(dataset_path="dataset/mtsair/images"):
    """
    Индексация всего датасета изображений.
    
    Args:
        dataset_path (str): Путь к директории с изображениями
    """
    # Создаем экземпляр поисковой системы
    search_engine = CLIPMultimodalSearchEngine()
    
    # Получаем список всех изображений
    image_files = []
    for root, dirs, files in os.walk(dataset_path):
        for file in files:
            if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                image_files.append(os.path.join(root, file))
    
    print(f"Найдено {len(image_files)} изображений для индексации")
    
    # Индексируем каждое изображение
    for i, image_path in enumerate(image_files):
        try:
            search_engine.add_image(image_path)
            print(f"[{i+1}/{len(image_files)}] Изображение {image_path} проиндексировано")
        except Exception as e:
            print(f"[{i+1}/{len(image_files)}] Ошибка при индексации {image_path}: {e}")
    
    # Сохраняем изменения в Milvus
    search_engine.collection.flush()
    print("Индексация завершена")

if __name__ == "__main__":
    # Если скрипт запущен напрямую, выполняем индексацию
    index_dataset()