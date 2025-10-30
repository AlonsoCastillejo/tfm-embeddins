from openai import OpenAI
from tqdm import tqdm
from .config import Config
import numpy as np

class EmbeddingsManager:

    def __init__(self):
        self.client = OpenAI(api_key=Config.OPENAI_API_KEY)

        # Rangos para normalización de features numéricas (ajustables)
        self.normalization_ranges = {
            'precio': {'min': 0, 'max': 1000000},      # 0 - 1M€
            'metros': {'min': 0, 'max': 500},          # 0 - 500m²
            'Habitaciones': {'min': 0, 'max': 10},     # 0 - 10 habitaciones
            'Baños': {'min': 0, 'max': 5},             # 0 - 5 baños
            'precio_por_m2': {'min': 0, 'max': 10000}  # 0 - 10k€/m²
        }

    # ============================================================================
    # NUEVO: MÉTODOS PARA EMBEDDINGS HÍBRIDOS (SEMÁNTICO + NUMÉRICO)
    # ============================================================================

    def normalize_value(self, value, feature_name):
        """Normaliza un valor numérico entre 0 y 1 usando min-max scaling"""
        if value is None or value == 0:
            return 0.0

        ranges = self.normalization_ranges.get(feature_name, {'min': 0, 'max': 1})
        min_val = ranges['min']
        max_val = ranges['max']

        # Min-max normalization con clipping
        normalized = (value - min_val) / (max_val - min_val)
        return max(0.0, min(1.0, normalized))

    def extract_numerical_features(self, metadata):
        """
        Extrae y normaliza features numéricas de los metadatos.
        Devuelve un vector de 5 dimensiones con features normalizadas.
        """
        features = []

        # Features en orden fijo (IMPORTANTE: mantener orden consistente)
        feature_keys = ['precio', 'metros', 'Habitaciones', 'Baños', 'precio_por_m2']

        for key in feature_keys:
            value = metadata.get(key, 0)
            normalized = self.normalize_value(value, key)
            features.append(normalized)

        return features

    def generate_hybrid_embedding(self, text, metadata=None, use_large_model=False):
        """
        Genera un embedding HÍBRIDO combinando:
        1. Embedding semántico del texto (3072 dims para large, 1536 para small)
        2. Features numéricas normalizadas (5 dims: precio, metros, hab, baños, precio/m²)

        Total: 3077 dims (large) o 1541 dims (small)
        """
        # 1. Generar embedding semántico del texto
        semantic_embedding = self.generate_embedding(text, use_large_model)

        # 2. Extraer features numéricas (si hay metadata)
        if metadata:
            numerical_features = self.extract_numerical_features(metadata)
        else:
            # Si no hay metadata, usar zeros
            numerical_features = [0.0] * 5

        # 3. Concatenar: [embedding_semántico, features_numéricas]
        hybrid_embedding = semantic_embedding + numerical_features

        return hybrid_embedding

    def generate_hybrid_embeddings_batch(self, texts, metadatas, use_large_model=False):
        """
        Genera embeddings híbridos para un batch de documentos.

        Args:
            texts: Lista de textos descriptivos
            metadatas: Lista de diccionarios con metadata estructurada
            use_large_model: Si usar modelo grande (3072 dims) o pequeño (1536 dims)

        Returns:
            Lista de embeddings híbridos
        """
        embeddings = []

        print(f"Generando embeddings híbridos (semántico + numérico)...")
        for text, metadata in tqdm(zip(texts, metadatas), desc="Embeddings híbridos", total=len(texts)):
            hybrid_embedding = self.generate_hybrid_embedding(text, metadata, use_large_model)
            embeddings.append(hybrid_embedding)

        print(f"✓ Embeddings híbridos generados: {len(embeddings[0])} dimensiones")
        print(f"  - Semánticas: {len(embeddings[0]) - 5} dims")
        print(f"  - Numéricas: 5 dims (precio, metros, habitaciones, baños, precio/m²)")
        return embeddings

    # ============================================================================
    # CÓDIGO ANTERIOR: EMBEDDINGS SOLO SEMÁNTICOS (MANTENIDO PARA REFERENCIA)
    # ============================================================================

    # Generar embedding para un texto
    def generate_embedding(self, text, use_large_model=False):

        model = Config.EMBEDDING_MODEL_LARGE if use_large_model else Config.EMBEDDING_MODEL_SMALL

        try:
            response = self.client.embeddings.create(
                model=model,
                input=text
            )
            return response.data[0].embedding
        except Exception as e:
            print(f"[Error] Error generando embedding: {e}")

            # Si el modelo grande falla ... (fallback al peke)
            if use_large_model:
                return self.generate_embedding(text, use_large_model=False)
            raise e

    # Generar embeddings para múltiples textos (VERSIÓN ANTERIOR - SIN FEATURES NUMÉRICAS)
    def generate_embeddings_batch(self, texts, use_large_model=False):

        embeddings = []

        print(f"Generando embeddings...")
        for text in tqdm(texts, desc="Embeddings"):
            embedding = self.generate_embedding(text, use_large_model)
            embeddings.append(embedding)

        print(" Embeddings generados correctamente.")
        return embeddings

