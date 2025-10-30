"""
Configuración global del sistema de búsqueda inmobiliaria.
Centraliza constantes y variables de entorno.
"""

import os
from dotenv import load_dotenv

# Cargar variables de entorno
load_dotenv()


class Config:
    """Configuración centralizada del sistema."""

    # === API Keys ===
    OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')

    # === Modelos de Embeddings ===
    EMBEDDING_MODEL_SMALL = "text-embedding-3-small"  # 1536 dims
    EMBEDDING_MODEL_LARGE = "text-embedding-3-large"  # 3072 dims

    # === ChromaDB ===
    CHROMADB_PATH = "chromadb"
    COLLECTION_NAME = "pisos"
    COLLECTION_NAME_GEO = "pisos_geo"

    # === Búsqueda ===
    MAX_RESULTS = 10
    DEFAULT_RESULTS = 5
    DEFAULT_GEO_WEIGHT = 0.3
    DEFAULT_MAX_DISTANCE_KM = 50

    # === Embeddings Extendidos ===
    EMBEDDING_DIM_SEMANTIC = 3072
    EMBEDDING_DIM_NUMERICAL = 3
    EMBEDDING_DIM_GEO = 2
    EMBEDDING_DIM_POI = 20
    EMBEDDING_DIM_TOTAL = 3097

    # === Geo-enriquecimiento ===
    DEFAULT_POI_RADIUS_M = 500
    # Factor de amplificación de coordenadas en embedding (reducido de 10.0 a 1.5 para balance geo/semantic)
    GEO_COORDINATE_AMPLIFICATION = 1.5

    # === Scoring ===
    SCORE_WEIGHT_LOCATION = 0.35
    SCORE_WEIGHT_SEMANTIC = 0.35
    SCORE_WEIGHT_POI = 0.15

    # Bonificaciones por características
    BONUS_ROOMS_MATCH = 0.10
    BONUS_BATHROOMS_MATCH = 0.05
    BONUS_AREA_MATCH = 0.08
    BONUS_PRICE_MATCH = 0.07

    # === Scoring Semántico ===
    # Divisor para conversión de distancia L2 a score
    # Embeddings extendidos tienen distancias ~1-3 (sin geo) o ~100-200 (con geo)
    SEMANTIC_DISTANCE_DIVISOR = 100

    # === Scoring de Relevancia ===
    # Bonificaciones por datos presentes
    BONUS_HAS_PRICE = 0.1
    BONUS_HAS_ROOMS = 0.05
    BONUS_HAS_AREA = 0.05
    # Peso del score semántico vs bonificación
    RELEVANCE_SEMANTIC_WEIGHT = 0.8

    # === Scoring de POIs ===
    # Máximo número de POIs para score óptimo
    POI_MAX_COUNT_FOR_SCORE = 5.0
    # Radio en metros para score máximo
    POI_MAX_DISTANCE_M = 500
    # Pesos para combinar distancia y cantidad
    POI_DISTANCE_WEIGHT = 0.6
    POI_COUNT_WEIGHT = 0.4

    # === Scoring Combinado con Geo Intent ===
    # Pesos cuando hay intención geográfica pero sin ubicación específica
    GEO_INTENT_SEMANTIC_WEIGHT = 0.3
    GEO_INTENT_POI_WEIGHT = 0.7

    # === Búsqueda y Filtrado ===
    # Multiplicadores de candidatos para filtrado posterior
    SEARCH_MULTIPLIER_WITH_LOCATION = 20  # 20x candidatos si hay ubicación específica
    SEARCH_MULTIPLIER_WITH_GEO_INTENT = 30  # 30x candidatos si hay intención geográfica
    # Límites máximos de candidatos
    MAX_CANDIDATES_WITH_LOCATION = 200
    MAX_CANDIDATES_WITH_GEO_INTENT = 300
