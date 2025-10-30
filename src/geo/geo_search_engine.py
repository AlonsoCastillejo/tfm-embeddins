"""
Motor de búsqueda geográfica con ranking híbrido.
Combina búsqueda semántica, ubicación geográfica y POIs.
"""

import numpy as np
import math
from typing import List, Dict, Optional, Any

from .geo_embeddings import GeoEmbeddingsGenerator
from .geo_enrichment import GeoEnricher
from ..core.config import Config

# Importar módulos auxiliares
from ..utils import geo_utils
from ..utils import query_processor
from ..utils import scoring
from ..utils.geo_utils import CoordinateValidator


class GeoSearchEngine:
    """Motor de búsqueda con capacidades geográficas."""

    def __init__(self, embeddings_manager, geo_embeddings_generator=None):
        """
        Inicializa el motor de búsqueda.

        Args:
            embeddings_manager: Gestor de embeddings de OpenAI
            geo_embeddings_generator: Generador de embeddings extendidos (opcional)
        """
        self.embeddings_manager = embeddings_manager
        self.geo_generator = geo_embeddings_generator or GeoEmbeddingsGenerator(embeddings_manager)
        self.geo_enricher = GeoEnricher()

    def search(self, collection: Any, query: str, n_results: int = 5,
               geo_weight: float = None, max_distance_km: float = None):
        """
        Realiza búsqueda con ranking geográfico.

        Args:
            collection: Colección de ChromaDB
            query: Query del usuario
            n_results: Número de resultados
            geo_weight: Peso del score geográfico (default: Config)
            max_distance_km: Distancia máxima en km (default: Config)

        Returns:
            Lista de resultados ordenados
        """
        geo_weight = geo_weight or Config.DEFAULT_GEO_WEIGHT
        max_distance_km = max_distance_km or Config.DEFAULT_MAX_DISTANCE_KM

        # 1. Analizar query
        geo_intent = query_processor.detect_geo_intent(query)
        has_geo_intent = any(geo_intent.values())
        query_coords = query_processor.extract_location(query, self.geo_enricher)
        query_features = query_processor.extract_numerical_features(query)

        # 2. Mejorar query
        if has_geo_intent:
            enhanced_query = query_processor.enhance_query_with_geo_context(query, geo_intent)
        else:
            enhanced_query = query_processor.expand_query_with_synonyms(query)

        print(f"Query original: {query}")
        print(f"Query mejorada: {enhanced_query}")

        # 3. Generar embedding de query
        query_embedding = self._create_query_embedding(enhanced_query, query_coords)

        # 4. Buscar en ChromaDB
        search_n = self._calculate_search_size(n_results, query_coords, has_geo_intent)
        results = collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=search_n
        )

        if not results['ids'] or not results['ids'][0]:
            return []

        # 5. Procesar y rankear resultados
        processed = self._process_results(
            results, query_coords, geo_intent, query_features,
            has_geo_intent, geo_weight, max_distance_km
        )

        # 6. Ordenar y retornar top N
        processed.sort(key=lambda x: x['score'], reverse=True)
        return processed[:n_results]

    def _create_query_embedding(self, query: str, query_coords: Optional[tuple]) -> np.ndarray:
        """Crea embedding extendido para la query."""
        # Embedding semántico
        semantic_emb = self.embeddings_manager.generate_embedding(query, use_large_model=True)
        if semantic_emb is None:
            raise ValueError("No se pudo generar embedding semántico")

        semantic_emb = np.array(semantic_emb, dtype=np.float32)

        # Features adicionales (dummy para queries)
        numerical_features = np.zeros(Config.EMBEDDING_DIM_NUMERICAL, dtype=np.float32)

        # Features geográficas (amplificadas si hay ubicación)
        if query_coords:
            lat, lon = query_coords
            lat_norm, lon_norm = geo_utils.normalize_geo_coordinates(lat, lon)
            # Amplificar para que compitan con dimensión semántica
            geo_features = np.array([lat_norm, lon_norm], dtype=np.float32) * Config.GEO_COORDINATE_AMPLIFICATION
        else:
            geo_features = np.zeros(Config.EMBEDDING_DIM_GEO, dtype=np.float32)

        poi_features = np.zeros(Config.EMBEDDING_DIM_POI, dtype=np.float32)

        # Concatenar
        return np.concatenate([semantic_emb, numerical_features, geo_features, poi_features])

    def _calculate_search_size(self, n_results: int, has_location: bool, has_geo_intent: bool) -> int:
        """Calcula cuántos resultados buscar inicialmente."""
        if has_location:
            return min(n_results * Config.SEARCH_MULTIPLIER_WITH_LOCATION,
                      Config.MAX_CANDIDATES_WITH_LOCATION)
        elif has_geo_intent:
            return min(n_results * Config.SEARCH_MULTIPLIER_WITH_GEO_INTENT,
                      Config.MAX_CANDIDATES_WITH_GEO_INTENT)
        else:
            return n_results

    def _process_results(self, results, query_coords, geo_intent, query_features,
                        has_geo_intent, geo_weight, max_distance_km):
        """Procesa resultados y calcula scores."""
        processed = []

        for i in range(len(results['ids'][0])):
            result_id = results['ids'][0][i]
            distance = results['distances'][0][i]
            metadata = results['metadatas'][0][i]
            document = results['documents'][0][i]

            # Calcular scores
            semantic_score = scoring.calculate_semantic_score(distance)
            relevance_score = scoring.calculate_relevance_score(distance, metadata)

            location_score = 0.0
            if query_coords:
                location_score = geo_utils.calculate_location_score(
                    query_coords, metadata.get('lat'), metadata.get('lon')
                )

            poi_score = 0.0
            if has_geo_intent:
                poi_score = scoring.calculate_poi_score(metadata.get('poi_data'), geo_intent)

            feature_bonus = scoring.calculate_feature_match_bonus(query_features, metadata)

            # Score combinado
            combined_score = scoring.combine_scores(
                relevance_score, location_score, poi_score, feature_bonus,
                has_location=bool(query_coords),
                has_geo_intent=has_geo_intent,
                geo_weight=geo_weight
            )

            processed.append({
                'id': result_id,
                'score': combined_score,
                'semantic_score': semantic_score,
                'relevance_score': relevance_score,
                'location_score': location_score,
                'geo_score': poi_score,
                'feature_bonus': feature_bonus,
                'distance': distance,
                'metadata': metadata,
                'document': document
            })

        # Filtrar por distancia máxima si corresponde
        if query_coords and max_distance_km:
            processed = self._filter_by_distance(processed, query_coords, max_distance_km)

        # Deduplicar resultados por coordenadas
        processed = self._deduplicate_results(processed)

        return processed

    def _deduplicate_results(self, results):
        """
        Elimina resultados duplicados basándose en coordenadas.
        Mantiene el resultado con mejor score para cada ubicación única.
        """
        seen_coords = {}
        deduplicated = []

        for result in results:
            meta = result['metadata']
            lat = meta.get('lat')
            lon = meta.get('lon')

            # Validar coordenadas con clase centralizada
            if CoordinateValidator.is_valid(lat, lon):
                # Crear key única (redondear a 6 decimales)
                coord_key = (round(float(lat), 6), round(float(lon), 6))

                # Si ya vimos estas coordenadas, mantener el de mejor score
                if coord_key in seen_coords:
                    existing_idx = seen_coords[coord_key]
                    if result['score'] > deduplicated[existing_idx]['score']:
                        deduplicated[existing_idx] = result
                else:
                    # Primera vez que vemos estas coordenadas
                    seen_coords[coord_key] = len(deduplicated)
                    deduplicated.append(result)
            else:
                # Sin coordenadas válidas, incluir de todos modos
                deduplicated.append(result)

        return deduplicated

    def _filter_by_distance(self, results, query_coords, max_distance_km):
        """Filtra resultados por distancia máxima."""
        filtered = []

        for result in results:
            lat = result['metadata'].get('lat')
            lon = result['metadata'].get('lon')

            if lat and lon and str(lat) != 'nan' and str(lon) != 'nan':
                try:
                    prop_lat = float(lat)
                    prop_lon = float(lon)

                    if not (math.isnan(prop_lat) or math.isnan(prop_lon)):
                        distance_km = geo_utils.calculate_haversine_distance(
                            query_coords[0], query_coords[1],
                            prop_lat, prop_lon
                        )

                        if distance_km <= max_distance_km:
                            result['distance_km'] = distance_km
                            filtered.append(result)
                except (ValueError, TypeError):
                    pass

        return filtered

    def format_result(self, result: Dict) -> str:
        """
        Formatea un resultado para display.

        Args:
            result: Diccionario con datos del resultado

        Returns:
            String formateado
        """
        metadata = result['metadata']
        lines = []

        # Scores
        lines.append(
            f"Score: {result['score']:.3f} | "
            f"Semántico: {result['semantic_score']:.3f} | "
            f"Ubicación: {result.get('location_score', 0):.3f} | "
            f"POIs: {result['geo_score']:.3f}"
        )

        # Título
        if metadata.get('title'):
            lines.append(f"Título: {metadata['title']}")

        # Ubicación
        if metadata.get('location') and metadata.get('city_name'):
            lines.append(f"Ubicación: {metadata['location']}, {metadata['city_name']}")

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
            lines.append(' | '.join(details))

        # URL
        if metadata.get('url'):
            lines.append(f"URL: {metadata['url']}")

        return '\n'.join(lines)


# Alias para compatibilidad
def search_with_geo_ranking(*args, **kwargs):
    """Alias para compatibilidad con código antiguo."""
    raise DeprecationWarning(
        "Use GeoSearchEngine.search() en su lugar. "
        "Ejemplo: engine.search(collection, query, n_results=5)"
    )
