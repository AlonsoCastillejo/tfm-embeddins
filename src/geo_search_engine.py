"""
Motor de búsqueda semántica con capacidades geográficas.
Implementa búsqueda con filtros y ranking geográfico.
"""

import json
import numpy as np
from typing import List, Dict, Optional, Tuple
from chromadb import Collection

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
        collection: Collection,
        query: str,
        n_results: int = 10,
        geo_weight: float = 0.3
    ) -> List[Dict]:
        """
        Realiza búsqueda semántica con ranking geográfico.

        Args:
            collection: Colección de ChromaDB
            query: Query del usuario
            n_results: Número de resultados a retornar
            geo_weight: Peso del score geográfico (0-1, default 0.3)

        Returns:
            Lista de resultados ordenados con scores combinados
        """
        # Detectar intención geográfica
        geo_intent = self.detect_geo_intent(query)
        has_geo_intent = any(geo_intent.values())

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
        semantic_embedding = self.embeddings_manager.generate_embedding(enhanced_query)
        if semantic_embedding is None:
            return []

        # Convertir embedding semántico a numpy array si es necesario
        if isinstance(semantic_embedding, list):
            semantic_embedding = np.array(semantic_embedding, dtype=np.float32)

        # Crear embedding extendido con features dummy (queries no tienen propiedades reales)
        # Estructura: semantic (3072) + numerical (3) + geo (2) + poi (20) = 3097 dims
        numerical_features = np.zeros(3, dtype=np.float32)  # Sin precio/habitaciones/área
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
        search_n = n_results * 3 if has_geo_intent else n_results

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

            # Score semántico base (1 - distancia normalizada)
            semantic_score = max(0, 1 - distance)

            # Score de relevancia (del SearchEngine base)
            relevance_score = self.calculate_relevance_score(distance, metadata)

            # Score geográfico
            geo_score = 0.0
            if has_geo_intent:
                poi_data = metadata.get('poi_data')
                geo_score = self.calculate_geo_score(poi_data, geo_intent)

            # Score combinado
            if has_geo_intent:
                # Combinar: semantic + relevance + geo
                combined_score = (
                    (1 - geo_weight) * relevance_score +
                    geo_weight * geo_score
                )
            else:
                combined_score = relevance_score

            processed_results.append({
                'id': result_id,
                'score': combined_score,
                'semantic_score': semantic_score,
                'relevance_score': relevance_score,
                'geo_score': geo_score,
                'distance': distance,
                'metadata': metadata,
                'document': document
            })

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
                      f"Relevancia: {result['relevance_score']:.4f}, Geo: {result['geo_score']:.4f})")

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
        collection: Collection,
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
