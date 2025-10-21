"""
Motor de búsqueda semántica con capacidades geográficas.
Implementa búsqueda con filtros y ranking geográfico.
"""

import json
import numpy as np
from typing import List, Dict, Optional, Tuple, Any
import math

from src.geo_embeddings import GeoEmbeddingsGenerator


class GeoSearchEngine:
    """Motor de búsqueda semántica con capacidades de filtrado geográfico."""

    def __init__(
        self,
        embeddings_manager,
        geo_embeddings_generator: Optional[GeoEmbeddingsGenerator] = None
    ):
        """
        Inicializa el motor de búsqueda geográfico.

        Args:
            embeddings_manager: Gestor de embeddings de OpenAI
            geo_embeddings_generator: Generador de embeddings extendidos (opcional)
        """
        self.embeddings_manager = embeddings_manager
        self.geo_generator = geo_embeddings_generator or GeoEmbeddingsGenerator(embeddings_manager)

        # Importar GeoEnricher para geocodificar lugares en queries
        from src.geo_enrichment import GeoEnricher
        self.geo_enricher = GeoEnricher()

        # Mapeo de términos para mejora de queries
        self.query_mapping = {
            'barato': 'económico asequible precio bajo',
            'caro': 'costoso lujoso premium alto precio',
            'grande': 'espacioso amplio',
            'pequeño': 'compacto acogedor',
            'piso': 'apartamento vivienda',
            'cerca': 'próximo cercano',
            'centro': 'céntrico downtown',
            'moderno': 'contemporáneo nuevo renovado'
        }

        # Palabras clave geográficas para detección de queries
        self.geo_keywords = {
            'metro': ['metro', 'subte', 'tren', 'estación'],
            'transport': ['transporte', 'bus', 'autobús', 'bici', 'bicycle'],
            'services': ['supermercado', 'mercado', 'farmacia', 'panadería', 'tienda'],
            'education': ['colegio', 'escuela', 'universidad', 'biblioteca'],
            'health': ['hospital', 'clínica', 'médico', 'centro de salud'],
            'leisure': ['parque', 'gimnasio', 'piscina', 'deportivo'],
            'culture': ['cine', 'teatro', 'museo', 'cultural']
        }

    def calculate_haversine_distance(
        self,
        lat1: float, lon1: float,
        lat2: float, lon2: float
    ) -> float:
        """
        Calcula la distancia haversine entre dos puntos geográficos.

        Args:
            lat1, lon1: Coordenadas del primer punto
            lat2, lon2: Coordenadas del segundo punto

        Returns:
            Distancia en kilómetros
        """
        # Radio de la Tierra en km
        R = 6371.0

        # Convertir grados a radianes
        lat1_rad = math.radians(lat1)
        lon1_rad = math.radians(lon1)
        lat2_rad = math.radians(lat2)
        lon2_rad = math.radians(lon2)

        # Diferencias
        dlat = lat2_rad - lat1_rad
        dlon = lon2_rad - lon1_rad

        # Fórmula haversine
        a = math.sin(dlat / 2)**2 + math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(dlon / 2)**2
        c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))

        distance = R * c
        return distance

    def calculate_location_score(
        self,
        query_coords: Optional[Tuple[float, float]],
        property_lat: Optional[float],
        property_lon: Optional[float]
    ) -> float:
        """
        Calcula score basado en distancia geográfica entre query y propiedad.

        Args:
            query_coords: Coordenadas extraídas de la query (lat, lon)
            property_lat: Latitud de la propiedad
            property_lon: Longitud de la propiedad

        Returns:
            Score entre 0 y 1 (1 = muy cerca, 0 = muy lejos)
        """
        if not query_coords or not property_lat or not property_lon:
            return 0.0

        try:
            # Convertir a float si son strings
            prop_lat = float(property_lat) if not isinstance(property_lat, float) else property_lat
            prop_lon = float(property_lon) if not isinstance(property_lon, float) else property_lon

            # Validar que no sean NaN
            if math.isnan(prop_lat) or math.isnan(prop_lon):
                return 0.0

            query_lat, query_lon = query_coords

            # Calcular distancia en km
            distance_km = self.calculate_haversine_distance(
                query_lat, query_lon,
                prop_lat, prop_lon
            )

            # Convertir distancia a score:
            # - Menos de 1 km: score 1.0
            # - Más de 50 km: score 0.0
            # - Entre 1 y 50 km: decaimiento exponencial
            if distance_km < 1:
                return 1.0
            elif distance_km > 50:
                return 0.0
            else:
                # Decaimiento exponencial suave
                return math.exp(-distance_km / 15)

        except (ValueError, TypeError):
            return 0.0

    def enhance_query(self, query: str) -> str:
        """
        Mejora la query con términos similares.

        Args:
            query: Query original

        Returns:
            Query mejorada
        """
        enhanced = query.lower()

        for term, expansion in self.query_mapping.items():
            if term in enhanced:
                enhanced = enhanced.replace(term, f"{term} {expansion}")

        return enhanced

    def calculate_relevance_score(self, distance: float, metadata: Dict) -> float:
        """
        Calcula score de relevancia base.

        Args:
            distance: Distancia vectorial
            metadata: Metadatos del resultado

        Returns:
            Score entre 0 y 1
        """
        # Score semántico base
        semantic_score = max(0, 1 - distance)

        # Bonificaciones por datos críticos
        critical_bonus = 0
        if metadata.get('price_raw'):
            critical_bonus += 0.1
        if metadata.get('rooms'):
            critical_bonus += 0.05
        if metadata.get('area_m2'):
            critical_bonus += 0.05

        # Score final
        final_score = semantic_score * 0.8 + critical_bonus

        return min(1.0, max(0, final_score))

    def extract_location_from_query(self, query: str) -> Optional[Tuple[float, float]]:
        """
        Extrae y geocodifica nombres de lugares mencionados en la query.

        Args:
            query: Query del usuario

        Returns:
            Tupla (lat, lon) si se encuentra una ubicación, None en caso contrario
        """
        # Ciudades españolas principales
        spanish_cities = {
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

        # Barrios conocidos de Madrid
        madrid_districts = {
            'la latina': 'La Latina, Madrid, España',
            'chueca': 'Chueca, Madrid, España',
            'malasaña': 'Malasaña, Madrid, España',
            'salamanca': 'Salamanca, Madrid, España',
            'chamberí': 'Chamberí, Madrid, España',
            'retiro': 'Retiro, Madrid, España',
            'sol': 'Sol, Madrid, España',
            'chamberi': 'Chamberí, Madrid, España',
        }

        query_lower = query.lower()

        # Intentar encontrar barrio primero (más específico)
        for district, full_address in madrid_districts.items():
            if district in query_lower:
                coords = self.geo_enricher.geocode_address(full_address)
                if coords:
                    print(f"📍 Ubicación detectada: {district.title()} → {coords}")
                    return coords

        # Si no hay barrio, intentar ciudad
        for city, full_address in spanish_cities.items():
            if city in query_lower:
                coords = self.geo_enricher.geocode_address(full_address)
                if coords:
                    print(f"📍 Ubicación detectada: {city.title()} → {coords}")
                    return coords

        return None

    def extract_numerical_features_from_query(self, query: str) -> Dict[str, Optional[int]]:
        """
        Extrae características numéricas de la query del usuario.

        Args:
            query: Query del usuario

        Returns:
            Diccionario con características detectadas
        """
        import re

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
        # Patrones: "3 habitaciones", "3 hab", "3 dormitorios", "3hab"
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
        # Patrones: "2 baños", "2 baño"
        bath_patterns = [
            r'(\d+)\s*(?:baños|baño)',
            r'(?:baños|baño):\s*(\d+)'
        ]
        for pattern in bath_patterns:
            match = re.search(pattern, query_lower)
            if match:
                features['bathrooms'] = int(match.group(1))
                break

        # Detectar área en m²
        # Patrones: "80 m2", "80m2", "80 metros"
        area_patterns = [
            r'(\d+)\s*(?:m2|m²|metros|metros cuadrados)',
        ]
        for pattern in area_patterns:
            match = re.search(pattern, query_lower)
            if match:
                area = int(match.group(1))
                # Considerar rango ±10%
                features['min_area'] = int(area * 0.9)
                features['max_area'] = int(area * 1.1)
                break

        # Detectar precio
        # Patrones: "200000€", "200k", "hasta 300000"
        price_patterns = [
            r'(?:hasta|máximo|max)\s*(\d+)k',
            r'(?:hasta|máximo|max)\s*(\d+)(?:€|euros)',
            r'(\d+)k',
        ]
        for pattern in price_patterns:
            match = re.search(pattern, query_lower)
            if match:
                price = int(match.group(1))
                # Si termina en 'k', multiplicar por 1000
                if 'k' in match.group(0).lower():
                    price *= 1000
                features['max_price'] = price
                break

        return features

    def calculate_feature_bonus(
        self,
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
        bonus = 0.0
        matches = 0
        total_checks = 0

        # Verificar habitaciones (peso: 0.1)
        if query_features['rooms'] is not None:
            total_checks += 1
            prop_rooms = metadata.get('rooms')
            if prop_rooms and str(prop_rooms) != 'nan':
                try:
                    if int(float(prop_rooms)) == query_features['rooms']:
                        bonus += 0.1
                        matches += 1
                except:
                    pass

        # Verificar baños (peso: 0.05)
        if query_features['bathrooms'] is not None:
            total_checks += 1
            prop_baths = metadata.get('bathrooms')
            if prop_baths and str(prop_baths) != 'nan':
                try:
                    if int(float(prop_baths)) == query_features['bathrooms']:
                        bonus += 0.05
                        matches += 1
                except:
                    pass

        # Verificar área (peso: 0.08)
        if query_features['min_area'] is not None:
            total_checks += 1
            prop_area = metadata.get('area_m2')
            if prop_area and str(prop_area) != 'nan':
                try:
                    area = float(prop_area)
                    if query_features['min_area'] <= area <= query_features['max_area']:
                        bonus += 0.08
                        matches += 1
                except:
                    pass

        # Verificar precio (peso: 0.07)
        if query_features['max_price'] is not None:
            total_checks += 1
            prop_price = metadata.get('price_raw')
            if prop_price and str(prop_price) != 'nan':
                try:
                    price = float(prop_price)
                    if price <= query_features['max_price']:
                        bonus += 0.07
                        matches += 1
                except:
                    pass

        return bonus

    def detect_geo_intent(self, query: str) -> Dict[str, bool]:
        """
        Detecta intención geográfica en la query.

        Args:
            query: Query del usuario

        Returns:
            Diccionario con categorías detectadas
        """
        query_lower = query.lower()
        detected = {}

        for category, keywords in self.geo_keywords.items():
            detected[category] = any(keyword in query_lower for keyword in keywords)

        # Detectar palabra "cerca"
        detected['proximity'] = 'cerca' in query_lower or 'próximo' in query_lower

        return detected

    def enhance_query_with_geo(self, query: str, geo_intent: Dict[str, bool]) -> str:
        """
        Mejora la query incorporando contexto geográfico.

        Args:
            query: Query original
            geo_intent: Intenciones geográficas detectadas

        Returns:
            Query mejorada
        """
        # Primero aplicar mejora base
        enhanced = self.enhance_query(query)

        # Añadir contexto geográfico si se detecta
        if geo_intent.get('proximity'):
            # Expandir términos de proximidad
            proximity_terms = ['cercano', 'próximo', 'a poca distancia', 'accesible']

            # Añadir términos según categorías detectadas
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

    def calculate_geo_score(
        self,
        poi_data_json: Optional[str],
        geo_intent: Dict[str, bool]
    ) -> float:
        """
        Calcula score adicional basado en POIs y intención geográfica.

        Args:
            poi_data_json: JSON con datos de POIs
            geo_intent: Intenciones geográficas detectadas

        Returns:
            Score entre 0 y 1
        """
        if not poi_data_json or poi_data_json == 'null' or not any(geo_intent.values()):
            return 0.0

        try:
            pois = json.loads(poi_data_json)
        except:
            return 0.0

        score = 0.0
        detected_categories = [cat for cat, detected in geo_intent.items()
                               if detected and cat != 'proximity']

        if not detected_categories:
            return 0.0

        # Calcular score por cada categoría detectada
        for category in detected_categories:
            # Mapear a nombres de categorías en POI data
            poi_category_map = {
                'metro': 'transport',
                'transport': 'transport',
                'services': 'services',
                'education': 'education',
                'health': 'health',
                'leisure': 'leisure',
                'culture': 'culture'
            }

            poi_cat = poi_category_map.get(category)
            if not poi_cat or poi_cat not in pois:
                continue

            cat_pois = pois[poi_cat]
            if not cat_pois:
                continue

            # Score basado en:
            # 1. Número de POIs (más es mejor, hasta un máximo)
            count_score = min(len(cat_pois) / 5.0, 1.0)  # Max 5 POIs

            # 2. Distancia del más cercano (más cerca es mejor)
            min_distance = min(poi['distance'] for poi in cat_pois)
            distance_score = max(0, 1 - (min_distance / 500))  # 500m es el radio

            # Combinar (60% distancia, 40% cantidad)
            category_score = 0.6 * distance_score + 0.4 * count_score
            score += category_score

        # Normalizar por número de categorías detectadas
        if detected_categories:
            score /= len(detected_categories)

        return score

    def search_with_geo_ranking(
        self,
        collection: Any,
        query: str,
        n_results: int = 10,
        geo_weight: float = 0.3,
        max_distance_km: Optional[float] = None
    ) -> List[Dict]:
        """
        Realiza búsqueda semántica con ranking geográfico.

        Args:
            collection: Colección de ChromaDB
            query: Query del usuario
            n_results: Número de resultados a retornar
            geo_weight: Peso del score geográfico (0-1, default 0.3)
            max_distance_km: Distancia máxima en km para filtrar resultados (None = sin filtro)

        Returns:
            Lista de resultados ordenados con scores combinados
        """
        # Detectar intención geográfica
        geo_intent = self.detect_geo_intent(query)
        has_geo_intent = any(geo_intent.values())

        # Extraer ubicación de la query (si menciona lugares)
        query_coords = self.extract_location_from_query(query)

        # Extraer características numéricas de la query
        query_features = self.extract_numerical_features_from_query(query)
        has_numeric_features = any(v is not None for v in query_features.values())

        # Mejorar query
        if has_geo_intent:
            enhanced_query = self.enhance_query_with_geo(query, geo_intent)
        else:
            enhanced_query = self.enhance_query(query)

        print(f"Query original: {query}")
        print(f"Query mejorada: {enhanced_query}")
        if has_geo_intent:
            print(f"Intención geográfica detectada: {[k for k, v in geo_intent.items() if v]}")

        # Generar embedding EXTENDIDO de la query
        # Nota: Las queries no tienen datos de propiedad, así que usamos valores dummy para features adicionales
        semantic_embedding = self.embeddings_manager.generate_embedding(enhanced_query, use_large_model=True)
        if semantic_embedding is None:
            return []

        # Convertir embedding semántico a numpy array si es necesario
        if isinstance(semantic_embedding, list):
            semantic_embedding = np.array(semantic_embedding, dtype=np.float32)

        # Crear embedding extendido con features dummy (queries no tienen propiedades reales)
        # Estructura: semantic (3072) + numerical (3) + geo (2) + poi (20) = 3097 dims
        numerical_features = np.zeros(3, dtype=np.float32)  # Sin precio/habitaciones/área

        # Features geográficas: usar coordenadas extraídas de la query si están disponibles
        if query_coords:
            lat, lon = query_coords
            # Normalizar usando la misma función que para las propiedades
            geo_features = np.array(
                self.geo_generator._normalize_geo_features(lat, lon),
                dtype=np.float32
            )

            # AMPLIFICAR coordenadas para que tengan más peso en la búsqueda vectorial
            # Factor de amplificación: 50x para que compitan con las 3072 dimensiones semánticas
            geo_features = geo_features * 50.0
        else:
            geo_features = np.zeros(2, dtype=np.float32)  # Sin ubicación específica

        poi_features = np.zeros(20, dtype=np.float32)  # Sin POIs específicos

        # Concatenar para formar embedding extendido
        query_embedding = np.concatenate([
            semantic_embedding,
            numerical_features,
            geo_features,
            poi_features
        ])

        # Convertir a lista para ChromaDB
        query_embedding_list = query_embedding.tolist()

        # Buscar más resultados de los necesarios para re-ranking
        # Si hay ubicación específica, buscar MUCHOS más para filtrar después
        if query_coords:
            search_n = min(n_results * 20, 200)  # Buscar 20x más, máx 200
        elif has_geo_intent:
            search_n = n_results * 3
        else:
            search_n = n_results

        # Realizar búsqueda en ChromaDB
        results = collection.query(
            query_embeddings=[query_embedding_list],
            n_results=search_n
        )

        if not results['ids'] or not results['ids'][0]:
            return []

        # Procesar resultados
        processed_results = []

        for i in range(len(results['ids'][0])):
            result_id = results['ids'][0][i]
            distance = results['distances'][0][i]
            metadata = results['metadatas'][0][i]
            document = results['documents'][0][i]

            # Score semántico base
            # IMPORTANTE: ChromaDB usa distancia L2 (euclidiana) por defecto
            # Con distancia L2, valores típicos: 0=idéntico, 50-100=muy diferente
            # Convertimos a score: usar decay exponencial
            # Para embeddings de 3097 dims, distancia ~60-80 es típica
            semantic_score = max(0, math.exp(-distance / 30))  # Decay exponencial

            # Score de relevancia (del SearchEngine base)
            relevance_score = self.calculate_relevance_score(distance, metadata)

            # Score geográfico basado en POIs
            geo_score = 0.0
            if has_geo_intent:
                poi_data = metadata.get('poi_data')
                geo_score = self.calculate_geo_score(poi_data, geo_intent)

            # Score de ubicación (distancia geográfica real)
            location_score = 0.0
            if query_coords:
                location_score = self.calculate_location_score(
                    query_coords,
                    metadata.get('lat'),
                    metadata.get('lon')
                )

            # Bonus por características numéricas
            feature_bonus = 0.0
            if has_numeric_features:
                feature_bonus = self.calculate_feature_bonus(query_features, metadata)

            # Score combinado
            if query_coords:
                # Si hay coordenadas específicas en la query, priorizar ubicación
                # 35% ubicación + 35% relevancia + 15% POIs + bonus features
                combined_score = (
                    0.35 * location_score +
                    0.35 * relevance_score +
                    0.15 * geo_score +
                    feature_bonus  # Hasta +0.3
                )
            elif has_geo_intent:
                # Si hay intención geo pero sin ubicación específica, usar POIs
                combined_score = (
                    (1 - geo_weight) * relevance_score +
                    geo_weight * geo_score +
                    feature_bonus  # Hasta +0.3
                )
            else:
                # Solo semántica + features
                combined_score = relevance_score + feature_bonus

            processed_results.append({
                'id': result_id,
                'score': combined_score,
                'semantic_score': semantic_score,
                'relevance_score': relevance_score,
                'geo_score': geo_score,
                'location_score': location_score,
                'feature_bonus': feature_bonus,
                'distance': distance,
                'metadata': metadata,
                'document': document
            })

        # Filtrar por distancia máxima si se especifica ubicación
        if query_coords and max_distance_km is not None:
            filtered_results = []
            for result in processed_results:
                # Calcular distancia real si no se ha calculado antes
                lat = result['metadata'].get('lat')
                lon = result['metadata'].get('lon')

                if lat and lon:
                    try:
                        prop_lat = float(lat) if not isinstance(lat, float) else lat
                        prop_lon = float(lon) if not isinstance(lon, float) else lon

                        if not (math.isnan(prop_lat) or math.isnan(prop_lon)):
                            distance_km = self.calculate_haversine_distance(
                                query_coords[0], query_coords[1],
                                prop_lat, prop_lon
                            )

                            # Solo incluir si está dentro del radio
                            if distance_km <= max_distance_km:
                                result['distance_km'] = distance_km
                                filtered_results.append(result)
                    except (ValueError, TypeError):
                        pass

            processed_results = filtered_results

        # Ordenar por score combinado
        processed_results.sort(key=lambda x: x['score'], reverse=True)

        # Retornar top n_results
        return processed_results[:n_results]

    def format_result_with_geo(self, result: Dict) -> str:
        """
        Formatea un resultado incluyendo información geográfica.

        Args:
            result: Diccionario con datos del resultado

        Returns:
            String formateado para display
        """
        metadata = result['metadata']
        output = []

        # Información básica
        output.append(f"Score: {result['score']:.4f} (Semántico: {result['semantic_score']:.4f}, "
                      f"Relevancia: {result['relevance_score']:.4f}, Ubicación: {result.get('location_score', 0):.4f}, "
                      f"Geo: {result['geo_score']:.4f})")

        if metadata.get('title'):
            output.append(f"Título: {metadata['title']}")

        if metadata.get('location') and metadata.get('city_name'):
            output.append(f"Ubicación: {metadata['location']}, {metadata['city_name']}")

        # Coordenadas
        if metadata.get('lat') and metadata.get('lon'):
            output.append(f"Coordenadas: {metadata['lat']}, {metadata['lon']}")

        # Características
        details = []
        if metadata.get('rooms'):
            details.append(f"{metadata['rooms']} hab")
        if metadata.get('bathrooms'):
            details.append(f"{metadata['bathrooms']} baños")
        if metadata.get('area_m2'):
            details.append(f"{metadata['area_m2']} m²")
        if metadata.get('price_raw'):
            details.append(f"{metadata['price_raw']} €")

        if details:
            output.append(' | '.join(details))

        # POIs destacados si hay score geográfico
        if result['geo_score'] > 0 and metadata.get('poi_data'):
            try:
                pois = json.loads(metadata['poi_data'])
                poi_summary = []

                for category, items in pois.items():
                    if items:
                        closest = items[0]
                        if closest['name'] != 'Sin nombre':
                            poi_summary.append(
                                f"{closest['name']} ({closest['distance']:.0f}m)"
                            )

                if poi_summary:
                    output.append(f"POIs cercanos: {', '.join(poi_summary[:3])}")
            except:
                pass

        if metadata.get('url'):
            output.append(f"URL: {metadata['url']}")

        return '\n'.join(output)

    def search_and_display_geo(
        self,
        collection: Any,
        query: str,
        n_results: int = 5,
        geo_weight: float = 0.3
    ):
        """
        Realiza búsqueda y muestra resultados con información geográfica.

        Args:
            collection: Colección de ChromaDB
            query: Query del usuario
            n_results: Número de resultados
            geo_weight: Peso del score geográfico
        """
        results = self.search_with_geo_ranking(collection, query, n_results, geo_weight)

        print(f"\n{'='*80}")
        print(f"Resultados para: '{query}'")
        print(f"{'='*80}\n")

        if not results:
            print("No se encontraron resultados.")
            return

        for i, result in enumerate(results, 1):
            print(f"\n--- Resultado {i} ---")
            print(self.format_result_with_geo(result))

        print(f"\n{'='*80}\n")


def main():
    """Función de ejemplo para testing."""
    print("GeoSearchEngine module loaded successfully!")
    print("\nPara usar este módulo, necesitas:")
    print("1. Una colección de ChromaDB con datos enriquecidos (lat, lon, poi_data)")
    print("2. Un EmbeddingsManager configurado")
    print("3. Ejecutar el script de ejemplo completo (example_geo_pipeline.py)")


if __name__ == "__main__":
    main()
