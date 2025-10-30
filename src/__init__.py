"""
TFM: Sistema de Búsqueda Inmobiliaria con Geo-Embeddings

Estructura modular organizada en:
- core: Configuración, base de datos, embeddings, procesamiento de datos
- geo: Enriquecimiento geográfico, geo-embeddings, búsqueda geográfica
- utils: Utilidades geográficas, procesamiento de queries, scoring
"""

__version__ = "1.3.0"

# Core modules
from .core import (
    Config,
    DatabaseManager,
    EmbeddingsManager,
    DataProcessor,
    QueryEnhancer,
)

# Geo modules
from .geo import (
    GeoEnricher,
    GeoEmbeddingsGenerator,
    GeoSearchEngine,
)

# Utils
from .utils import (
    geo_utils,
    query_processor,
    scoring,
    PropertySearchEngine,
)

__all__ = [
    # Core
    'Config',
    'DatabaseManager',
    'EmbeddingsManager',
    'DataProcessor',
    'QueryEnhancer',
    # Geo
    'GeoEnricher',
    'GeoEmbeddingsGenerator',
    'GeoSearchEngine',
    # Utils
    'geo_utils',
    'query_processor',
    'scoring',
    'PropertySearchEngine',
]