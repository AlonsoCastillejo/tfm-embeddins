"""
Cálculo de scores para ranking de resultados.
Incluye scoring semántico, geográfico, POIs y características.
"""

import json
import math
from typing import Dict, Optional
from ..core.config import Config


def calculate_semantic_score(distance: float) -> float:
    """
    Convierte distancia vectorial L2 a score semántico.

    Args:
        distance: Distancia L2 de ChromaDB

    Returns:
        Score entre 0 y 1
    """
    # ChromaDB usa distancia L2 (euclidiana)
    # Para embeddings extendidos de 3097 dims con geo amplificado:
    # - Sin geo: distancias típicas ~1-3
    # - Con geo (amp=1.5x): distancias típicas ~100-200
    return max(0, math.exp(-distance / Config.SEMANTIC_DISTANCE_DIVISOR))


def calculate_relevance_score(distance: float, metadata: Dict) -> float:
    """
    Calcula score de relevancia considerando distancia y completitud de datos.

    Args:
        distance: Distancia vectorial
        metadata: Metadatos de la propiedad

    Returns:
        Score entre 0 y 1
    """
    # Score semántico base
    semantic = calculate_semantic_score(distance)

    # Bonificación por datos críticos presentes
    bonus = 0
    if metadata.get('price_raw'):
        bonus += Config.BONUS_HAS_PRICE
    if metadata.get('rooms'):
        bonus += Config.BONUS_HAS_ROOMS
    if metadata.get('area_m2'):
        bonus += Config.BONUS_HAS_AREA

    # Combinar
    final_score = semantic * Config.RELEVANCE_SEMANTIC_WEIGHT + bonus

    return min(1.0, max(0, final_score))


def calculate_feature_match_bonus(
    query_features: Dict[str, Optional[int]],
    metadata: Dict
) -> float:
    """
    Calcula bonus por coincidencia de características numéricas.

    Args:
        query_features: Características extraídas de la query
        metadata: Metadatos de la propiedad

    Returns:
        Bonus entre 0 y 0.3
    """
    # Definición de checks: (query_key, metadata_key, check_func, bonus)
    checks = [
        # Habitaciones: match exacto
        (
            'rooms',
            'rooms',
            lambda q_val, p_val: int(float(p_val)) == q_val,
            Config.BONUS_ROOMS_MATCH
        ),
        # Baños: match exacto
        (
            'bathrooms',
            'bathrooms',
            lambda q_val, p_val: int(float(p_val)) == q_val,
            Config.BONUS_BATHROOMS_MATCH
        ),
        # Área: en rango
        (
            'min_area',
            'area_m2',
            lambda q_val, p_val: query_features['min_area'] <= float(p_val) <= query_features['max_area'],
            Config.BONUS_AREA_MATCH
        ),
        # Precio: menor o igual
        (
            'max_price',
            'price_raw',
            lambda q_val, p_val: float(p_val) <= q_val,
            Config.BONUS_PRICE_MATCH
        ),
    ]

    bonus = 0.0
    for query_key, meta_key, check_func, bonus_value in checks:
        query_val = query_features.get(query_key)
        if query_val is None:
            continue

        prop_val = metadata.get(meta_key)
        if not prop_val or str(prop_val) == 'nan':
            continue

        try:
            if check_func(query_val, prop_val):
                bonus += bonus_value
        except (ValueError, TypeError):
            pass

    return bonus


def calculate_poi_score(poi_data_json: Optional[str], geo_intent: Dict[str, bool]) -> float:
    """
    Calcula score basado en POIs cercanos y la intención geográfica.

    Args:
        poi_data_json: JSON con datos de POIs
        geo_intent: Intenciones geográficas detectadas

    Returns:
        Score entre 0 y 1
    """
    if not poi_data_json or poi_data_json == 'null':
        return 0.0

    if not any(geo_intent.values()):
        return 0.0

    try:
        pois = json.loads(poi_data_json)
    except:
        return 0.0

    detected_categories = [
        cat for cat, detected in geo_intent.items()
        if detected and cat != 'proximity'
    ]

    if not detected_categories:
        return 0.0

    # Mapeo de categorías
    category_map = {
        'metro': 'transport',
        'transport': 'transport',
        'services': 'services',
        'education': 'education',
        'health': 'health',
        'leisure': 'leisure',
        'culture': 'culture'
    }

    score = 0.0

    for category in detected_categories:
        poi_cat = category_map.get(category)
        if not poi_cat or poi_cat not in pois:
            continue

        cat_pois = pois[poi_cat]
        if not cat_pois:
            continue

        # Score basado en cantidad y distancia
        count_score = min(len(cat_pois) / Config.POI_MAX_COUNT_FOR_SCORE, 1.0)
        min_distance = min(poi['distance'] for poi in cat_pois)
        distance_score = max(0, 1 - (min_distance / Config.POI_MAX_DISTANCE_M))

        # Combinar distancia y cantidad
        category_score = (Config.POI_DISTANCE_WEIGHT * distance_score +
                         Config.POI_COUNT_WEIGHT * count_score)
        score += category_score

    # Normalizar por número de categorías
    if detected_categories:
        score /= len(detected_categories)

    return score


def combine_scores(
    relevance_score: float,
    location_score: float,
    poi_score: float,
    feature_bonus: float,
    has_location: bool = False,
    has_geo_intent: bool = False,
    geo_weight: float = 0.3
) -> float:
    """
    Combina todos los scores en un score final.

    Args:
        relevance_score: Score de relevancia semántica
        location_score: Score de ubicación geográfica
        poi_score: Score de POIs
        feature_bonus: Bonus por características
        has_location: Si la query tiene ubicación específica
        has_geo_intent: Si hay intención geográfica
        geo_weight: Peso del score geográfico

    Returns:
        Score final combinado
    """
    if has_location:
        # Priorizar ubicación
        combined = (
            Config.SCORE_WEIGHT_LOCATION * location_score +
            Config.SCORE_WEIGHT_SEMANTIC * relevance_score +
            Config.SCORE_WEIGHT_POI * poi_score +
            feature_bonus
        )
    elif has_geo_intent:
        # Dar MÁS peso a POIs cuando hay intención geográfica
        combined = (
            Config.GEO_INTENT_SEMANTIC_WEIGHT * relevance_score +
            Config.GEO_INTENT_POI_WEIGHT * poi_score +
            feature_bonus
        )
    else:
        # Solo semántica
        combined = relevance_score + feature_bonus

    return combined
