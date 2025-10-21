"""
Módulo para generar embeddings geográficos extendidos.
Combina embeddings semánticos de OpenAI con features geográficas y de POIs.
"""

import numpy as np
from typing import List, Optional, Tuple
import pandas as pd
from tqdm import tqdm

from src.embeddings_manager import EmbeddingsManager
from src.geo_enrichment import GeoEnricher


class GeoEmbeddingsGenerator:
    """Genera embeddings extendidos con información geográfica."""

    def __init__(
        self,
        embeddings_manager: Optional[EmbeddingsManager] = None,
        geo_enricher: Optional[GeoEnricher] = None
    ):
        """
        Inicializa el generador de embeddings geográficos.

        Args:
            embeddings_manager: Gestor de embeddings de OpenAI (se crea uno si no se proporciona)
            geo_enricher: Enriquecedor geográfico (se crea uno si no se proporciona)
        """
        self.embeddings_manager = embeddings_manager or EmbeddingsManager()
        self.geo_enricher = geo_enricher or GeoEnricher()

        # Dimensiones de embeddings
        self.semantic_dim = 3072  # text-embedding-3-large
        self.numerical_dim = 3    # precio, habitaciones, m2
        self.geo_dim = 2          # lat, lon
        self.poi_dim = 20         # features de POIs

        self.total_dim = self.semantic_dim + self.numerical_dim + self.geo_dim + self.poi_dim
        print(f"Dimensión total de embeddings extendidos: {self.total_dim}")

    def _normalize_numerical_features(self, row: pd.Series) -> List[float]:
        """
        Extrae y normaliza features numéricas de la propiedad.

        Args:
            row: Fila del DataFrame con datos de propiedad

        Returns:
            Vector de 3 features normalizadas [precio, habitaciones, m2]
        """
        features = []

        # Precio (normalizado log scale) - mapear diferentes nombres de columna
        price_raw = row.get('price_raw') or row.get('precio')
        try:
            price = float(price_raw) if pd.notna(price_raw) else 0
            # Log scale: ln(precio/100000) normalizado a [-1, 1]
            if price > 0:
                normalized_price = np.tanh(np.log(price / 100000))
            else:
                normalized_price = 0.0
        except:
            normalized_price = 0.0
        features.append(normalized_price)

        # Habitaciones (normalizado a [0, 1]) - mapear diferentes nombres
        rooms = row.get('rooms') or row.get('Habitaciones')
        try:
            rooms_val = float(rooms) if pd.notna(rooms) else 0
            # Normalizar asumiendo rango típico 1-5 habitaciones
            normalized_rooms = min(rooms_val / 5.0, 1.0)
        except:
            normalized_rooms = 0.0
        features.append(normalized_rooms)

        # Área en m2 (normalizado log scale) - mapear diferentes nombres
        area = row.get('area_m2') or row.get('metros')
        try:
            area_val = float(area) if pd.notna(area) else 0
            # Log scale: ln(area/100) normalizado a [-1, 1]
            if area_val > 0:
                normalized_area = np.tanh(np.log(area_val / 100))
            else:
                normalized_area = 0.0
        except:
            normalized_area = 0.0
        features.append(normalized_area)

        return features

    def _normalize_geo_features(self, lat: Optional[float], lon: Optional[float]) -> List[float]:
        """
        Normaliza coordenadas geográficas.

        Args:
            lat: Latitud
            lon: Longitud

        Returns:
            Vector de 2 features normalizadas [lat_norm, lon_norm]
        """
        if lat is None or lon is None or pd.isna(lat) or pd.isna(lon):
            return [0.0, 0.0]

        # Normalizar latitud a [-1, 1] (España: ~36° a 43.5°)
        # Centro: 40°, rango: ±4°
        lat_norm = np.tanh((lat - 40.0) / 4.0)

        # Normalizar longitud a [-1, 1] (España: ~-9° a 3°)
        # Centro: -3°, rango: ±6°
        lon_norm = np.tanh((lon + 3.0) / 6.0)

        return [lat_norm, lon_norm]

    def generate_extended_text(self, row: pd.Series, poi_data_json: Optional[str] = None) -> str:
        """
        Genera texto extendido incluyendo información de POIs para embeddings semánticos.

        Args:
            row: Fila del DataFrame con datos de propiedad
            poi_data_json: JSON string con datos de POIs (opcional)

        Returns:
            Texto descriptivo extendido con información geográfica
        """
        # Texto base (existente)
        base_parts = []

        # Título (mapear diferentes nombres de columna)
        titulo = row.get('title') or row.get('titulo')
        if pd.notna(titulo):
            base_parts.append(f"Título: {titulo}")

        # Ubicación (barrio/distrito)
        barrio = row.get('location') or row.get('barrio')
        if pd.notna(barrio):
            base_parts.append(f"Ubicación: {barrio}")

        # Ciudad
        ciudad = row.get('city_name') or row.get('localidad')
        if pd.notna(ciudad):
            base_parts.append(f"Ciudad: {ciudad}")

        # Características numéricas (mapear diferentes nombres)
        habitaciones = row.get('rooms') or row.get('Habitaciones')
        if pd.notna(habitaciones):
            base_parts.append(f"{habitaciones} habitaciones")

        banos = row.get('bathrooms') or row.get('Baños')
        if pd.notna(banos):
            base_parts.append(f"{banos} baños")

        area = row.get('area_m2') or row.get('metros')
        if pd.notna(area):
            base_parts.append(f"{area} m²")

        precio = row.get('price_raw') or row.get('precio')
        if pd.notna(precio):
            base_parts.append(f"Precio: {precio} €")

        base_text = '. '.join(base_parts)

        # Añadir información de POIs si está disponible
        if pd.notna(poi_data_json) and isinstance(poi_data_json, str) and poi_data_json != 'null':
            import json
            try:
                pois = json.loads(poi_data_json)
                poi_parts = []

                # Resumen de POIs cercanos
                for category, items in pois.items():
                    if items:
                        # Traducir categorías
                        category_names = {
                            'transport': 'transporte',
                            'services': 'servicios',
                            'education': 'educación',
                            'health': 'salud',
                            'leisure': 'ocio',
                            'culture': 'cultura'
                        }
                        cat_name = category_names.get(category, category)

                        # Mencionar los más cercanos
                        top_3 = items[:3]
                        names = [poi['name'] for poi in top_3 if poi['name'] != 'Sin nombre']

                        if names:
                            poi_parts.append(f"Cerca de {cat_name}: {', '.join(names[:2])}")

                if poi_parts:
                    poi_text = '. '.join(poi_parts)
                    base_text = f"{base_text}. {poi_text}"

            except json.JSONDecodeError:
                pass

        return base_text

    def generate_embedding(
        self,
        row: pd.Series,
        enhanced_text: Optional[str] = None
    ) -> Optional[np.ndarray]:
        """
        Genera un embedding extendido para una propiedad.

        Args:
            row: Fila del DataFrame con todos los datos necesarios
            enhanced_text: Texto descriptivo ya generado (opcional)

        Returns:
            Array numpy de dimensión total_dim con embedding extendido
            None si falta algún componente crítico
        """
        # 1. Embedding semántico (3072d)
        if enhanced_text is None:
            enhanced_text = self.generate_extended_text(row, row.get('poi_data'))

        semantic_emb = self.embeddings_manager.generate_embedding(enhanced_text)
        if semantic_emb is None:
            return None

        # 2. Features numéricas (3d)
        numerical_features = self._normalize_numerical_features(row)

        # 3. Features geográficas (2d)
        lat = row.get('lat')
        lon = row.get('lon')
        geo_features = self._normalize_geo_features(lat, lon)

        # 4. Features de POIs (20d)
        poi_data_json = row.get('poi_data')
        poi_features = self.geo_enricher.generate_poi_features(poi_data_json)

        # Concatenar todos los componentes
        extended_embedding = np.concatenate([
            semantic_emb,
            np.array(numerical_features, dtype=np.float32),
            np.array(geo_features, dtype=np.float32),
            np.array(poi_features, dtype=np.float32)
        ])

        return extended_embedding

    def generate_embeddings_batch(
        self,
        df: pd.DataFrame,
        batch_size: int = 100
    ) -> Tuple[List[np.ndarray], List[str]]:
        """
        Genera embeddings extendidos para un batch de propiedades.

        Args:
            df: DataFrame con propiedades enriquecidas (debe tener lat, lon, poi_data)
            batch_size: Tamaño del batch para procesamiento en paralelo

        Returns:
            Tupla de (embeddings, textos_descriptivos)
        """
        embeddings = []
        texts = []

        # Generar textos extendidos primero
        print("Generando textos descriptivos extendidos...")
        for idx, row in tqdm(df.iterrows(), total=len(df)):
            text = self.generate_extended_text(row, row.get('poi_data'))
            texts.append(text)

        # Generar embeddings semánticos en batch
        print("Generando embeddings semánticos...")
        semantic_embeddings = self.embeddings_manager.generate_embeddings_batch(texts, use_large_model=True)

        # Añadir features adicionales a cada embedding
        print("Añadiendo features geográficas y de POIs...")
        for idx, semantic_emb in enumerate(tqdm(semantic_embeddings, total=len(semantic_embeddings))):
            if semantic_emb is None:
                embeddings.append(None)
                continue

            # Obtener la fila correspondiente del DataFrame
            row = df.iloc[idx]

            # Features numéricas
            numerical_features = self._normalize_numerical_features(row)

            # Features geográficas
            lat = row.get('lat')
            lon = row.get('lon')
            geo_features = self._normalize_geo_features(lat, lon)

            # Features de POIs
            poi_data_json = row.get('poi_data')
            poi_features = self.geo_enricher.generate_poi_features(poi_data_json)

            # Concatenar
            extended_embedding = np.concatenate([
                semantic_emb,
                np.array(numerical_features, dtype=np.float32),
                np.array(geo_features, dtype=np.float32),
                np.array(poi_features, dtype=np.float32)
            ])

            embeddings.append(extended_embedding)

        return embeddings, texts

    def get_embedding_info(self) -> dict:
        """
        Retorna información sobre la estructura de los embeddings.

        Returns:
            Diccionario con información de dimensiones y componentes
        """
        return {
            'total_dimension': self.total_dim,
            'components': {
                'semantic': {
                    'dimension': self.semantic_dim,
                    'range': [0, self.semantic_dim],
                    'description': 'Embedding semántico de OpenAI text-embedding-3-large'
                },
                'numerical': {
                    'dimension': self.numerical_dim,
                    'range': [self.semantic_dim, self.semantic_dim + self.numerical_dim],
                    'description': 'Features numéricas: precio, habitaciones, área',
                    'features': ['precio_norm', 'habitaciones_norm', 'area_norm']
                },
                'geographic': {
                    'dimension': self.geo_dim,
                    'range': [
                        self.semantic_dim + self.numerical_dim,
                        self.semantic_dim + self.numerical_dim + self.geo_dim
                    ],
                    'description': 'Coordenadas normalizadas',
                    'features': ['lat_norm', 'lon_norm']
                },
                'poi': {
                    'dimension': self.poi_dim,
                    'range': [
                        self.semantic_dim + self.numerical_dim + self.geo_dim,
                        self.total_dim
                    ],
                    'description': 'Features de puntos de interés cercanos',
                    'features': [
                        'count_transport', 'count_services', 'count_education',
                        'count_health', 'count_leisure', 'count_culture',
                        'mindist_transport', 'mindist_services', 'mindist_education',
                        'mindist_health', 'mindist_leisure', 'mindist_culture',
                        'density_transport', 'density_services', 'density_education',
                        'density_health', 'density_leisure', 'density_culture',
                        'total_pois', 'avg_distance_top5'
                    ]
                }
            }
        }


def main():
    """Función de ejemplo para testing del módulo."""
    import pandas as pd

    # Crear datos de ejemplo
    sample_data = {
        'title': 'Piso luminoso en centro',
        'location': 'Centro',
        'city_name': 'Madrid',
        'rooms': 3,
        'bathrooms': 2,
        'area_m2': 85,
        'price_raw': 250000,
        'lat': 40.4168,
        'lon': -3.7038,
        'poi_data': '{"transport": [{"name": "Metro Sol", "distance": 150}], "services": [{"name": "Mercadona", "distance": 200}]}'
    }

    df = pd.DataFrame([sample_data])

    # Generar embedding
    generator = GeoEmbeddingsGenerator()

    print("Información de estructura de embeddings:")
    import json
    print(json.dumps(generator.get_embedding_info(), indent=2, ensure_ascii=False))

    print("\nGenerando embedding de ejemplo...")
    embedding = generator.generate_embedding(df.iloc[0])

    if embedding is not None:
        print(f"Embedding generado exitosamente!")
        print(f"  Dimensión: {len(embedding)}")
        print(f"  Primeros 5 valores semánticos: {embedding[:5]}")
        print(f"  Features numéricas: {embedding[3072:3075]}")
        print(f"  Features geográficas: {embedding[3075:3077]}")
        print(f"  Features POI (primeras 5): {embedding[3077:3082]}")


if __name__ == "__main__":
    main()
