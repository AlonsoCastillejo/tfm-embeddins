"""
Utilidades geográficas para cálculos de distancia y scoring de ubicación.
"""

import math
from typing import Optional, Tuple, Union, List
import pandas as pd


def calculate_haversine_distance(
    lat1: float, lon1: float,
    lat2: float, lon2: float,
    unit: str = 'km'
) -> float:
    """
    Calcula la distancia entre dos puntos geográficos usando la fórmula de Haversine.

    Args:
        lat1, lon1: Coordenadas del primer punto
        lat2, lon2: Coordenadas del segundo punto
        unit: Unidad de retorno ('km' para kilómetros, 'm' para metros)

    Returns:
        Distancia en la unidad especificada
    """
    # Radio de la Tierra
    R_KM = 6371.0
    R_M = 6371000.0
    R = R_M if unit.lower() == 'm' else R_KM

    # Convertir grados a radianes
    lat1_rad = math.radians(lat1)
    lon1_rad = math.radians(lon1)
    lat2_rad = math.radians(lat2)
    lon2_rad = math.radians(lon2)

    # Diferencias
    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad

    # Fórmula haversine
    a = (math.sin(dlat / 2)**2 +
         math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(dlon / 2)**2)
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))

    return R * c


def calculate_location_score(
    query_coords: Optional[Tuple[float, float]],
    property_lat: Optional[float],
    property_lon: Optional[float]
) -> float:
    """
    Calcula score basado en distancia geográfica.

    Args:
        query_coords: Coordenadas de la query (lat, lon)
        property_lat: Latitud de la propiedad
        property_lon: Longitud de la propiedad

    Returns:
        Score entre 0 y 1 (1=muy cerca, 0=muy lejos)
    """
    if not query_coords or not property_lat or not property_lon:
        return 0.0

    try:
        # Validar coordenadas
        prop_lat = float(property_lat)
        prop_lon = float(property_lon)

        if math.isnan(prop_lat) or math.isnan(prop_lon):
            return 0.0

        query_lat, query_lon = query_coords

        # Calcular distancia
        distance_km = calculate_haversine_distance(
            query_lat, query_lon,
            prop_lat, prop_lon
        )

        # Convertir a score con decaimiento exponencial
        # <1 km: score 1.0
        # >50 km: score 0.0
        if distance_km < 1:
            return 1.0
        elif distance_km > 50:
            return 0.0
        else:
            return math.exp(-distance_km / 15)

    except (ValueError, TypeError):
        return 0.0


def normalize_geo_coordinates(
    lat: Optional[float],
    lon: Optional[float],
    return_as_list: bool = False
) -> Union[Tuple[float, float], List[float]]:
    """
    Normaliza coordenadas geográficas para embeddings (España).

    Maneja múltiples tipos de valores inválidos: None, NaN (pandas y float),
    y valores no convertibles a float.

    Args:
        lat: Latitud (None retorna [0.0, 0.0])
        lon: Longitud
        return_as_list: Si True retorna lista, si False retorna tupla

    Returns:
        Coordenadas normalizadas a [-1, 1] como tupla o lista

    Examples:
        >>> normalize_geo_coordinates(40.4168, -3.7038)
        (0.10394..., -0.11654...)

        >>> normalize_geo_coordinates(None, None, return_as_list=True)
        [0.0, 0.0]
    """
    # Manejar None
    if lat is None or lon is None:
        return [0.0, 0.0] if return_as_list else (0.0, 0.0)

    # Manejar NaN de pandas
    try:
        if pd.isna(lat) or pd.isna(lon):
            return [0.0, 0.0] if return_as_list else (0.0, 0.0)
    except (TypeError, ValueError):
        pass

    # Conversión segura a float
    try:
        lat_val = float(lat)
        lon_val = float(lon)
    except (ValueError, TypeError):
        return [0.0, 0.0] if return_as_list else (0.0, 0.0)

    # Validar NaN float
    if math.isnan(lat_val) or math.isnan(lon_val):
        return [0.0, 0.0] if return_as_list else (0.0, 0.0)

    # Normalizar para España
    # Latitud: ~36° a 43.5° → centro 40°, rango ±4°
    lat_norm = math.tanh((lat_val - 40.0) / 4.0)

    # Longitud: ~-9° a 3° → centro -3°, rango ±6°
    lon_norm = math.tanh((lon_val + 3.0) / 6.0)

    return [lat_norm, lon_norm] if return_as_list else (lat_norm, lon_norm)


class CoordinateValidator:
    """
    Validador centralizado de coordenadas geográficas.

    Proporciona métodos para validar coordenadas de forma consistente
    en todo el proyecto, eliminando código repetido.
    """

    @staticmethod
    def is_valid(lat: any, lon: any) -> bool:
        """
        Valida si las coordenadas son válidas y utilizables.

        Args:
            lat: Latitud (puede ser None, NaN, string, float, etc.)
            lon: Longitud

        Returns:
            True si las coordenadas son válidas, False en caso contrario

        Examples:
            >>> CoordinateValidator.is_valid(40.4168, -3.7038)
            True

            >>> CoordinateValidator.is_valid(None, -3.7038)
            False

            >>> CoordinateValidator.is_valid('nan', -3.7038)
            False
        """
        # Check None
        if lat is None or lon is None:
            return False

        # Check pandas NaN
        try:
            if pd.isna(lat) or pd.isna(lon):
                return False
        except (TypeError, ValueError):
            pass

        # Check string 'nan'
        if isinstance(lat, str) and lat.lower() in ('nan', 'none', ''):
            return False
        if isinstance(lon, str) and lon.lower() in ('nan', 'none', ''):
            return False

        # Try conversion to float
        try:
            lat_val = float(lat)
            lon_val = float(lon)
        except (ValueError, TypeError):
            return False

        # Check float NaN
        if math.isnan(lat_val) or math.isnan(lon_val):
            return False

        # Check valid range (basic sanity check)
        if not (-90 <= lat_val <= 90) or not (-180 <= lon_val <= 180):
            return False

        return True

    @staticmethod
    def get_safe(lat: any, lon: any, default: Tuple[float, float] = (0.0, 0.0)) -> Tuple[float, float]:
        """
        Obtiene coordenadas válidas o retorna valor por defecto.

        Args:
            lat: Latitud
            lon: Longitud
            default: Valor por defecto si las coordenadas son inválidas

        Returns:
            Tupla (lat, lon) válida o valor por defecto

        Examples:
            >>> CoordinateValidator.get_safe(40.4168, -3.7038)
            (40.4168, -3.7038)

            >>> CoordinateValidator.get_safe(None, None)
            (0.0, 0.0)
        """
        if CoordinateValidator.is_valid(lat, lon):
            return (float(lat), float(lon))
        return default
