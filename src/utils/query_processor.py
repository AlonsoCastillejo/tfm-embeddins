"""
Procesamiento y análisis de queries de usuario.
Extrae características, ubicaciones e intenciones geográficas.
"""

import re
from typing import Dict, Optional, Tuple

# Import opcional de LLM extractor (lazy import)
_llm_extractor = None

def _get_llm_extractor():
    """Obtiene instancia del LLM extractor (lazy loading)."""
    global _llm_extractor
    if _llm_extractor is None:
        try:
            from .llm_location_extractor import get_llm_extractor
            _llm_extractor = get_llm_extractor()
        except Exception:
            pass
    return _llm_extractor


# === Diccionarios de Mapeo ===

QUERY_SYNONYMS = {
    'barato': 'económico asequible precio bajo',
    'caro': 'costoso lujoso premium alto precio',
    'grande': 'espacioso amplio',
    'pequeño': 'compacto acogedor',
    'piso': 'apartamento vivienda',
    'cerca': 'próximo cercano',
    'centro': 'céntrico downtown',
    'moderno': 'contemporáneo nuevo renovado'
}

GEO_KEYWORDS = {
    'metro': ['metro', 'subte', 'tren', 'estación'],
    'transport': ['transporte', 'bus', 'autobús', 'bici', 'bicycle'],
    'services': ['supermercado', 'mercado', 'farmacia', 'panadería', 'tienda'],
    'education': ['colegio', 'escuela', 'universidad', 'biblioteca'],
    'health': ['hospital', 'clínica', 'médico', 'centro de salud'],
    'leisure': ['parque', 'gimnasio', 'piscina', 'deportivo'],
    'culture': ['cine', 'teatro', 'museo', 'cultural']
}

SPANISH_CITIES = {
    'madrid': 'Madrid, España',
    'barcelona': 'Barcelona, España',
    'sevilla': 'Sevilla, España',
    'valencia': 'Valencia, España',
    'zaragoza': 'Zaragoza, España',
    'málaga': 'Málaga, España',
    'murcia': 'Murcia, España',
    'bilbao': 'Bilbao, España',
    'alicante': 'Alicante, España',
    'córdoba': 'Córdoba, España',
}

MADRID_DISTRICTS = {
    'la latina': 'La Latina, Madrid, España',
    'chueca': 'Chueca, Madrid, España',
    'malasaña': 'Malasaña, Madrid, España',
    'salamanca': 'Salamanca, Madrid, España',
    'chamberí': 'Chamberí, Madrid, España',
    'retiro': 'Retiro, Madrid, España',
    'sol': 'Sol, Madrid, España',
    'chamberi': 'Chamberí, Madrid, España',
}


# === Funciones de Procesamiento ===

def expand_query_with_synonyms(query: str) -> str:
    """
    Expande la query añadiendo sinónimos.

    Args:
        query: Query original

    Returns:
        Query expandida con sinónimos
    """
    expanded = query.lower()

    for term, expansion in QUERY_SYNONYMS.items():
        if term in expanded:
            expanded = expanded.replace(term, f"{term} {expansion}")

    return expanded


def detect_geo_intent(query: str) -> Dict[str, bool]:
    """
    Detecta intención geográfica en la query.

    Args:
        query: Query del usuario

    Returns:
        Dict con categorías geo detectadas
    """
    query_lower = query.lower()
    detected = {}

    for category, keywords in GEO_KEYWORDS.items():
        detected[category] = any(keyword in query_lower for keyword in keywords)

    # Detectar proximidad
    detected['proximity'] = 'cerca' in query_lower or 'próximo' in query_lower

    return detected


def extract_location(query: str, geo_enricher, use_llm: bool = True) -> Optional[Tuple[float, float]]:
    """
    Extrae y geocodifica ubicaciones mencionadas en la query.

    Args:
        query: Query del usuario
        geo_enricher: Instancia de GeoEnricher para geocoding
        use_llm: Si True, usa LLM para detectar barrios específicos (default: True)

    Returns:
        Tupla (lat, lon) si se encuentra ubicación, None si no
    """
    query_lower = query.lower()

    # ESTRATEGIA: Si query tiene "ciudad + algo más", usar LLM primero para detectar barrio
    # Patrón típico: "piso en madrid carabanchel" → detectar barrio específico
    has_potential_district = any(
        city in query_lower and len(query_lower.split(city)[1].strip()) > 2
        for city in SPANISH_CITIES.keys()
    )

    # MÉTODO 1 (PRIORIDAD): LLM si detecta patrón ciudad+barrio
    if use_llm and has_potential_district:
        llm_extractor = _get_llm_extractor()
        if llm_extractor:
            try:
                coords = llm_extractor.extract_and_geocode(query, geo_enricher)
                if coords:
                    return coords  # LLM encontró barrio específico
            except Exception:
                pass  # Si falla, continuar con métodos tradicionales

    # MÉTODO 2: Buscar barrios en diccionario (rápido, gratis)
    for district, full_address in MADRID_DISTRICTS.items():
        if district in query_lower:
            coords = geo_enricher.geocode_address(full_address)
            if coords:
                print(f"📍 Ubicación detectada: {district.title()} → {coords}")
                return coords

    # MÉTODO 3: Buscar solo ciudades (fallback si no hay barrio)
    for city, full_address in SPANISH_CITIES.items():
        if city in query_lower:
            coords = geo_enricher.geocode_address(full_address)
            if coords:
                print(f"📍 Ubicación detectada: {city.title()} → {coords}")
                return coords

    # MÉTODO 4: LLM como último recurso (si no usó antes)
    if use_llm and not has_potential_district:
        llm_extractor = _get_llm_extractor()
        if llm_extractor:
            try:
                coords = llm_extractor.extract_and_geocode(query, geo_enricher)
                if coords:
                    return coords
            except Exception:
                pass

    return None


def extract_numerical_features(query: str) -> Dict[str, Optional[int]]:
    """
    Extrae características numéricas de la query.

    Args:
        query: Query del usuario

    Returns:
        Dict con características detectadas
    """
    query_lower = query.lower()

    features = {
        'rooms': None,
        'bathrooms': None,
        'min_area': None,
        'max_area': None,
        'min_price': None,
        'max_price': None
    }

    # Detectar habitaciones
    rooms_patterns = [
        r'(\d+)\s*(?:habitaciones|habitación|hab|dormitorios|dormitorio)',
        r'(?:habitaciones|hab|dormitorios):\s*(\d+)'
    ]
    for pattern in rooms_patterns:
        match = re.search(pattern, query_lower)
        if match:
            features['rooms'] = int(match.group(1))
            break

    # Detectar baños
    bath_patterns = [
        r'(\d+)\s*(?:baños|baño)',
        r'(?:baños|baño):\s*(\d+)'
    ]
    for pattern in bath_patterns:
        match = re.search(pattern, query_lower)
        if match:
            features['bathrooms'] = int(match.group(1))
            break

    # Detectar área (±10% de rango)
    area_patterns = [r'(\d+)\s*(?:m2|m²|metros|metros cuadrados)']
    for pattern in area_patterns:
        match = re.search(pattern, query_lower)
        if match:
            area = int(match.group(1))
            features['min_area'] = int(area * 0.9)
            features['max_area'] = int(area * 1.1)
            break

    # Detectar precio
    price_patterns = [
        r'(?:hasta|máximo|max)\s*(\d+)k',
        r'(?:hasta|máximo|max)\s*(\d+)(?:€|euros)',
        r'(\d+)k',
    ]
    for pattern in price_patterns:
        match = re.search(pattern, query_lower)
        if match:
            price = int(match.group(1))
            if 'k' in match.group(0).lower():
                price *= 1000
            features['max_price'] = price
            break

    return features


def enhance_query_with_geo_context(query: str, geo_intent: Dict[str, bool]) -> str:
    """
    Mejora query incorporando contexto geográfico.

    Args:
        query: Query original
        geo_intent: Intenciones geo detectadas

    Returns:
        Query mejorada
    """
    # Expandir sinónimos primero
    enhanced = expand_query_with_synonyms(query)

    # Añadir contexto geo si se detecta proximidad
    if geo_intent.get('proximity'):
        for category, detected in geo_intent.items():
            if detected and category != 'proximity':
                if category == 'metro':
                    enhanced += ' estación de metro cercana transporte público'
                elif category == 'transport':
                    enhanced += ' bien comunicado acceso transporte'
                elif category == 'services':
                    enhanced += ' servicios comercios supermercados'
                elif category == 'education':
                    enhanced += ' zona escolar centros educativos'
                elif category == 'health':
                    enhanced += ' zona sanitaria centros de salud'
                elif category == 'leisure':
                    enhanced += ' zona de ocio espacios recreativos'
                elif category == 'culture':
                    enhanced += ' zona cultural actividades'

    return enhanced
