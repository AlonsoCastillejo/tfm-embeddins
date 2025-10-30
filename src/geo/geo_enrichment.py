"""
Módulo de enriquecimiento geográfico para propiedades inmobiliarias.
Realiza geocoding de direcciones y consulta POIs cercanos usando OpenStreetMap.
"""

import time
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import pandas as pd
from geopy.geocoders import Nominatim
from geopy.exc import GeocoderTimedOut, GeocoderServiceError
import overpy
from tqdm import tqdm

from ..utils.geo_utils import calculate_haversine_distance


class GeoEnricher:
    """Enriquece datos de propiedades con información geográfica y POIs."""

    def __init__(
        self,
        user_agent: str = "tfm_property_search",
        cache_file: str = "./cache/geocoding_cache.json",
        poi_cache_file: str = "./cache/poi_cache.json",
        delay_seconds: float = 1.0,
        overpass_delay: float = 2.0
    ):
        """
        Inicializa el enriquecedor geográfico.

        Args:
            user_agent: Identificador para Nominatim (requerido por OpenStreetMap)
            cache_file: Ruta al archivo de caché para geocoding
            poi_cache_file: Ruta al archivo de caché para POIs
            delay_seconds: Delay entre llamadas a Nominatim
            overpass_delay: Delay entre llamadas a Overpass API (más alto por rate limits)
        """
        self.geolocator = Nominatim(user_agent=user_agent, timeout=10)
        self.overpass_api = overpy.Overpass()
        self.cache_file = Path(cache_file)
        self.poi_cache_file = Path(poi_cache_file)
        self.delay = delay_seconds
        self.overpass_delay = overpass_delay

        # Crear directorio de caché si no existe
        self.cache_file.parent.mkdir(parents=True, exist_ok=True)

        # Cargar cachés existentes
        self.geocoding_cache = self._load_cache()
        self.poi_cache = self._load_poi_cache()

    def _load_cache(self) -> Dict[str, Tuple[float, float]]:
        """Carga el caché de geocoding desde disco."""
        if self.cache_file.exists():
            with open(self.cache_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        return {}

    def _save_cache(self):
        """Guarda el caché de geocoding a disco."""
        with open(self.cache_file, 'w', encoding='utf-8') as f:
            json.dump(self.geocoding_cache, f, ensure_ascii=False, indent=2)

    def _load_poi_cache(self) -> Dict[str, Dict]:
        """Carga el caché de POIs desde disco."""
        if self.poi_cache_file.exists():
            with open(self.poi_cache_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        return {}

    def _save_poi_cache(self):
        """Guarda el caché de POIs a disco."""
        with open(self.poi_cache_file, 'w', encoding='utf-8') as f:
            json.dump(self.poi_cache, f, ensure_ascii=False, indent=2)

    def _get_poi_cache_key(self, lat: float, lon: float, radius: int) -> str:
        """Genera clave de caché para POIs."""
        # Redondear coordenadas para cachear ubicaciones cercanas
        lat_rounded = round(lat, 4)
        lon_rounded = round(lon, 4)
        return f"{lat_rounded},{lon_rounded},{radius}"

    def _build_address(self, row: pd.Series) -> str:
        """
        Construye una dirección completa desde las columnas del CSV.

        Args:
            row: Fila del DataFrame con columnas de dirección

        Returns:
            Dirección formateada como string
        """
        parts = []

        # Dirección específica (limpiar prefijos comunes)
        if pd.notna(row.get('direccion')):
            direccion = str(row['direccion'])
            # Limpiar prefijos comunes que interfieren con geocoding
            prefixes_to_remove = ['venta en ', 'alquiler en ', 'piso en ', 'apartamento en ']
            for prefix in prefixes_to_remove:
                if direccion.lower().startswith(prefix):
                    direccion = direccion[len(prefix):]
                    break
            # Limpiar "cerca de" que también puede causar problemas
            if ', cerca de ' in direccion:
                # Tomar solo la parte principal antes de "cerca de"
                direccion = direccion.split(', cerca de ')[0]
            parts.append(direccion.strip())

        # Barrio (mejor para geocoding que distrito en Barcelona)
        if pd.notna(row.get('barrio')):
            parts.append(str(row['barrio']))

        # Localidad
        if pd.notna(row.get('localidad')):
            parts.append(str(row['localidad']))

        # Código postal (convertir a formato correcto con ceros a la izquierda)
        codigo_postal = row.get('codigo_postal') or row.get('postal_code')
        if pd.notna(codigo_postal):
            try:
                # Convertir a entero y luego a string con formato 08XXX
                cp_int = int(float(codigo_postal))
                cp_str = f"{cp_int:05d}"  # Formato con 5 dígitos, rellenando con ceros
                parts.append(cp_str)
            except (ValueError, TypeError):
                pass

        # Provincia (solo si es diferente de la localidad)
        if pd.notna(row.get('provincia')):
            provincia = str(row['provincia'])
            localidad = str(row.get('localidad', ''))
            if provincia.lower() != localidad.lower():
                parts.append(provincia)

        # Siempre añadir España para mejorar precisión
        parts.append('España')

        return ', '.join(parts)

    def geocode_address(self, address: str, max_retries: int = 3) -> Optional[Tuple[float, float]]:
        """
        Convierte una dirección a coordenadas lat/lon usando Nominatim.
        Implementa fallback con diferentes niveles de especificidad.

        Args:
            address: Dirección completa como string
            max_retries: Número máximo de reintentos en caso de error

        Returns:
            Tupla (latitud, longitud) o None si falla el geocoding
        """
        # Verificar caché primero
        if address in self.geocoding_cache:
            return tuple(self.geocoding_cache[address])

        # Intentar con dirección completa primero
        coords = self._try_geocode(address, max_retries)

        # Si falla, intentar con estrategias de fallback
        if not coords:
            # Estrategia 1: Si la dirección tiene calle sin número, intentar con barrio/ciudad/CP
            parts = [p.strip() for p in address.split(',')]
            if len(parts) >= 3:
                # Intentar solo con barrio, ciudad, código postal, país
                fallback_address = ', '.join(parts[1:])
                coords = self._try_geocode(fallback_address, max_retries=1)

                # Estrategia 2: Solo ciudad y código postal
                if not coords and len(parts) >= 4:
                    fallback_address = ', '.join([parts[2], parts[3], parts[-1]])  # ciudad, CP, España
                    coords = self._try_geocode(fallback_address, max_retries=1)

        if coords:
            # Guardar en caché con la dirección original
            self.geocoding_cache[address] = coords
            self._save_cache()
            return coords

        return None

    def _try_geocode(self, address: str, max_retries: int = 3) -> Optional[Tuple[float, float]]:
        """
        Intenta geocodificar una dirección con reintentos.

        Args:
            address: Dirección a geocodificar
            max_retries: Número máximo de reintentos

        Returns:
            Tupla (lat, lon) o None si falla
        """
        for attempt in range(max_retries):
            try:
                time.sleep(self.delay)  # Respetar rate limits
                location = self.geolocator.geocode(address)

                if location:
                    return (location.latitude, location.longitude)
                else:
                    return None

            except GeocoderTimedOut:
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)  # Backoff exponencial
                    continue
                return None

            except GeocoderServiceError as e:
                if attempt == 0:  # Solo mostrar error la primera vez
                    print(f"⚠️  Error de servicio geocoding: {e}")
                return None

        return None

    def query_pois_nearby(
        self,
        lat: float,
        lon: float,
        radius_meters: int = 500,
        max_retries: int = 3
    ) -> Dict[str, List[Dict]]:
        """
        Consulta POIs cercanos usando Overpass API (OpenStreetMap).
        Usa una sola query combinada para reducir carga en el servidor.

        Args:
            lat: Latitud del punto central
            lon: Longitud del punto central
            radius_meters: Radio de búsqueda en metros
            max_retries: Número máximo de reintentos

        Returns:
            Diccionario con categorías de POIs y sus datos
        """
        # Verificar caché primero
        cache_key = self._get_poi_cache_key(lat, lon, radius_meters)
        if cache_key in self.poi_cache:
            return self.poi_cache[cache_key]

        # Construir UNA query combinada para todas las categorías
        # Esto reduce dramáticamente el número de peticiones
        query = f"""
        [out:json][timeout:25];
        (
          // Transport
          node["station"="subway"](around:{radius_meters},{lat},{lon});
          node["station"="train"](around:{radius_meters},{lat},{lon});
          node["amenity"="bus_station"](around:{radius_meters},{lat},{lon});

          // Services
          node["shop"="supermarket"](around:{radius_meters},{lat},{lon});
          node["amenity"="pharmacy"](around:{radius_meters},{lat},{lon});

          // Education
          node["amenity"="school"](around:{radius_meters},{lat},{lon});

          // Health
          node["amenity"="hospital"](around:{radius_meters},{lat},{lon});
          node["amenity"="clinic"](around:{radius_meters},{lat},{lon});

          // Leisure
          node["leisure"="park"](around:{radius_meters},{lat},{lon});

          // Culture
          node["tourism"="museum"](around:{radius_meters},{lat},{lon});
        );
        out body;
        """

        # Intentar query con reintentos y backoff exponencial
        for attempt in range(max_retries):
            try:
                if attempt > 0:
                    wait_time = self.overpass_delay * (2 ** attempt)
                    print(f"  Reintentando en {wait_time:.1f}s...")
                    time.sleep(wait_time)
                else:
                    time.sleep(self.overpass_delay)

                result = self.overpass_api.query(query)

                # Procesar resultados y categorizar
                results = self._categorize_pois(result, lat, lon)

                # Guardar en caché
                self.poi_cache[cache_key] = results
                self._save_poi_cache()

                return results

            except Exception as e:
                error_msg = str(e).lower()
                if 'too many requests' in error_msg or 'load too high' in error_msg:
                    if attempt < max_retries - 1:
                        print(f"  ⚠️  Overpass API sobrecargado, esperando...")
                        continue
                    else:
                        print(f"  ⚠️  Overpass API no disponible después de {max_retries} intentos")
                        return {}
                else:
                    print(f"  Error consultando POIs: {e}")
                    return {}

        return {}

    def _categorize_pois(self, result, center_lat: float, center_lon: float) -> Dict[str, List[Dict]]:
        """
        Categoriza los POIs obtenidos de Overpass.

        Args:
            result: Resultado de Overpass API
            center_lat: Latitud central
            center_lon: Longitud central

        Returns:
            Diccionario con POIs categorizados
        """
        # Mapeo de tags a categorías
        tag_to_category = {
            'subway': 'transport',
            'train': 'transport',
            'bus_station': 'transport',
            'supermarket': 'services',
            'pharmacy': 'services',
            'school': 'education',
            'hospital': 'health',
            'clinic': 'health',
            'park': 'leisure',
            'museum': 'culture'
        }

        results = {
            'transport': [],
            'services': [],
            'education': [],
            'health': [],
            'leisure': [],
            'culture': []
        }

        # Procesar nodos
        for node in result.nodes:
            # Determinar categoría desde los tags
            poi_type = None
            category = None

            for key, value in node.tags.items():
                tag_value = f"{key}={value}" if key in ['station', 'shop', 'amenity', 'leisure', 'tourism'] else None
                if tag_value:
                    poi_type = value
                    category = tag_to_category.get(value)
                    if category:
                        break

            if category:
                poi_data = {
                    'type': poi_type,
                    'name': node.tags.get('name', 'Sin nombre'),
                    'lat': float(node.lat),
                    'lon': float(node.lon),
                    'distance': self._haversine_distance(
                        center_lat, center_lon, float(node.lat), float(node.lon)
                    )
                }
                results[category].append(poi_data)

        # Ordenar cada categoría por distancia
        for category in results:
            results[category].sort(key=lambda x: x['distance'])

        return results

    def _haversine_distance(self, lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        """
        Calcula distancia entre dos puntos usando fórmula de Haversine.

        Returns:
            Distancia en metros
        """
        return calculate_haversine_distance(lat1, lon1, lat2, lon2, unit='m')

    def _enrich_single_property(self, idx: int, row: pd.Series, radius_meters: int) -> Dict:
        """
        Enriquece una sola propiedad con geocoding y POIs.

        Args:
            idx: Índice de la fila
            row: Fila del DataFrame
            radius_meters: Radio de búsqueda para POIs

        Returns:
            Diccionario con datos enriquecidos
        """
        address = self._build_address(row)
        coords = self.geocode_address(address)

        if coords:
            lat, lon = coords
            # Consultar POIs con manejo robusto de errores
            try:
                pois = self.query_pois_nearby(lat, lon, radius_meters)
            except Exception as e:
                print(f"Error consultando POIs para {address}: {e}")
                pois = {}

            return {
                'index': idx,
                'address': address,
                'lat': lat,
                'lon': lon,
                'poi_data': json.dumps(pois, ensure_ascii=False)
            }
        else:
            print(f"No se pudo geocodificar: {address}")
            return {
                'index': idx,
                'address': address,
                'lat': None,
                'lon': None,
                'poi_data': None
            }

    def enrich_dataframe(
        self,
        df: pd.DataFrame,
        radius_meters: int = 500
    ) -> pd.DataFrame:
        """
        Enriquece un DataFrame completo con geocoding y POIs.

        Args:
            df: DataFrame con columnas de dirección
            radius_meters: Radio de búsqueda para POIs

        Returns:
            DataFrame enriquecido con columnas lat, lon y poi_data
        """
        # Procesar cada propiedad
        enriched_data = [
            self._enrich_single_property(idx, row, radius_meters)
            for idx, row in tqdm(df.iterrows(), total=len(df), desc="Enriqueciendo propiedades")
        ]

        # Crear DataFrame enriquecido y mergear con original
        enriched_df = pd.DataFrame(enriched_data)
        result_df = df.copy()
        result_df['lat'] = enriched_df['lat'].values
        result_df['lon'] = enriched_df['lon'].values
        result_df['poi_data'] = enriched_df['poi_data'].values

        return result_df

    def generate_poi_features(self, poi_data_json: str) -> List[float]:
        """
        Genera vector de features numéricas desde datos de POIs.

        Args:
            poi_data_json: JSON string con datos de POIs

        Returns:
            Vector de 20 features numéricas NORMALIZADAS a [0, 1]:
            - 6 features de conteo (número de POIs por categoría, norm. max=10)
            - 6 features de distancia mínima por categoría (norm. max=500m)
            - 6 features de densidad (POIs por km², norm. max=50)
            - 2 features agregadas (total POIs norm. max=50, distancia promedio norm. max=500m)
        """
        if not poi_data_json or poi_data_json == 'null':
            return [0.0] * 20

        try:
            pois = json.loads(poi_data_json)
        except:
            return [0.0] * 20

        features = []
        categories = ['transport', 'services', 'education', 'health', 'leisure', 'culture']

        # Conteos por categoría (6 features) - NORMALIZADOS a [0, 1]
        # Asumimos que 10 POIs en una categoría es el máximo razonable en 500m
        counts = [len(pois.get(cat, [])) for cat in categories]
        normalized_counts = [min(count / 10.0, 1.0) for count in counts]
        features.extend(normalized_counts)

        # Distancia mínima por categoría (6 features)
        # Normalizado: 0 si no hay POIs, sino 1 - (dist_min / 500)
        min_distances = []
        for cat in categories:
            cat_pois = pois.get(cat, [])
            if cat_pois:
                min_dist = min(poi['distance'] for poi in cat_pois)
                normalized = max(0, 1 - (min_dist / 500))  # 500m es el radio máximo
                min_distances.append(normalized)
            else:
                min_distances.append(0.0)
        features.extend(min_distances)

        # Densidad por categoría (6 features) - NORMALIZADAS a [0, 1]
        # POIs por km² en área de búsqueda
        area_km2 = 3.14159 * (0.5 ** 2)  # Área del círculo de 500m radio
        densities = [count / area_km2 for count in counts]
        # Normalizar: asumimos densidad máxima de ~50 POIs/km² como referencia urbana alta
        normalized_densities = [min(density / 50.0, 1.0) for density in densities]
        features.extend(normalized_densities)

        # Features agregadas (2 features)
        total_pois = sum(counts)
        # Normalizar total: asumimos máximo razonable de 50 POIs en 500m
        normalized_total = min(total_pois / 50.0, 1.0)
        features.append(normalized_total)

        # Distancia promedio a los 5 POIs más cercanos
        all_distances = []
        for cat in categories:
            for poi in pois.get(cat, []):
                all_distances.append(poi['distance'])

        if all_distances:
            all_distances.sort()
            top_5 = all_distances[:5]
            avg_dist = sum(top_5) / len(top_5)
            normalized_avg = max(0, 1 - (avg_dist / 500))
            features.append(normalized_avg)
        else:
            features.append(0.0)

        return features


def main():
    """Función de ejemplo para testing del módulo."""
    # Ejemplo de uso
    enricher = GeoEnricher()

    # Test de geocoding
    test_address = "Calle Gran Via 1, Madrid, España"
    coords = enricher.geocode_address(test_address)
    print(f"Geocoding de '{test_address}':")
    print(f"  Coordenadas: {coords}")

    if coords:
        lat, lon = coords
        # Test de POIs
        pois = enricher.query_pois_nearby(lat, lon, radius_meters=500)
        print(f"\nPOIs encontrados en 500m:")
        for category, items in pois.items():
            print(f"  {category}: {len(items)} POIs")
            if items:
                print(f"    Más cercano: {items[0]['name']} ({items[0]['distance']:.0f}m)")


if __name__ == "__main__":
    main()
