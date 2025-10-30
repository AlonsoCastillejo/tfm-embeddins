#!/usr/bin/env python3
"""
Script para corregir las coordenadas incorrectas en la base de datos.
Identifica propiedades con coordenadas erróneas y las actualiza.
"""

import sys
from pathlib import Path
import chromadb
import json
import numpy as np
from tqdm import tqdm

# Setup path
ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.core.config import Config
from src.core.embeddings_manager import EmbeddingsManager
from src.geo.geo_embeddings import GeoEmbeddingsGenerator
from src.geo.geo_enrichment import GeoEnricher

def fix_coordinates():
    """Corrige las coordenadas incorrectas en la base de datos."""

    print("🔧 Corrección de coordenadas en ChromaDB")
    print("=" * 80)

    # Conectar a ChromaDB
    client = chromadb.PersistentClient(path=Config.CHROMADB_PATH)

    try:
        collection = client.get_collection('pisos_geo')
        print(f"✅ Colección 'pisos_geo' cargada: {collection.count()} documentos")
    except:
        print("❌ No se encontró la colección 'pisos_geo'")
        return

    # Cargar el caché corregido
    cache_file = Path(ROOT_DIR) / 'cache' / 'geocoding_cache.json'
    with open(cache_file, 'r') as f:
        geocoding_cache = json.load(f)

    # Coordenadas incorrectas conocidas
    wrong_coords = [40.6265535, -4.0268806]

    # Obtener todas las propiedades
    print("\n📋 Buscando propiedades con coordenadas incorrectas...")
    all_data = collection.get()

    affected_ids = []
    affected_metadata = []

    for i, (id_, meta) in enumerate(zip(all_data['ids'], all_data['metadatas'])):
        lat = meta.get('lat')
        lon = meta.get('lon')

        if lat and lon:
            try:
                lat_f = float(lat)
                lon_f = float(lon)

                # Verificar si son las coordenadas incorrectas
                if abs(lat_f - wrong_coords[0]) < 0.001 and abs(lon_f - wrong_coords[1]) < 0.001:
                    affected_ids.append(id_)
                    affected_metadata.append(meta)
                    location = meta.get('location', '')
                    city = meta.get('city_name', '')
                    print(f"  ❌ Encontrada: {location}, {city} - ID: {id_[:20]}...")
            except:
                pass

    if not affected_ids:
        print("✅ No se encontraron propiedades con coordenadas incorrectas")
        return

    print(f"\n🔍 Encontradas {len(affected_ids)} propiedades afectadas")

    # Inicializar generadores
    print("\n🔄 Inicializando generadores de embeddings...")
    embeddings_manager = EmbeddingsManager()
    geo_enricher = GeoEnricher()
    geo_generator = GeoEmbeddingsGenerator(embeddings_manager, geo_enricher)

    # Procesar cada propiedad afectada
    print("\n📝 Actualizando propiedades...")

    # Mapeo de ubicaciones a coordenadas correctas
    location_fixes = {
        'Las Fuentes-Cartuja Baja': [41.638038, -0.8506182],
        'Barrios Rurales del Norte': [41.6864429, -0.8248408]
    }

    updated_count = 0

    for id_, meta in tqdm(zip(affected_ids, affected_metadata), total=len(affected_ids)):
        location = meta.get('location', '')

        # Buscar coordenadas correctas
        new_lat, new_lon = None, None
        for loc_key, coords in location_fixes.items():
            if loc_key in location:
                new_lat, new_lon = coords
                break

        if new_lat and new_lon:
            # Actualizar metadata
            meta['lat'] = str(new_lat)
            meta['lon'] = str(new_lon)

            # Obtener el documento original
            doc_data = collection.get(ids=[id_])
            document = doc_data['documents'][0]

            # Regenerar embedding con coordenadas correctas
            print(f"\n  🔄 Regenerando embedding para: {location}")

            # Crear embedding extendido
            text_embedding = embeddings_manager.generate_embedding(document, use_large_model=True)

            # Features numéricas
            numerical_features = np.zeros(3)
            if meta.get('price_raw'):
                try:
                    numerical_features[0] = float(meta['price_raw']) / 1000000
                except:
                    pass
            if meta.get('rooms'):
                try:
                    numerical_features[1] = float(meta['rooms']) / 10
                except:
                    pass
            if meta.get('area_m2'):
                try:
                    numerical_features[2] = float(meta['area_m2']) / 500
                except:
                    pass

            # Features geográficas (coordenadas amplificadas)
            geo_features = np.array([new_lat, new_lon]) * Config.GEO_COORDINATE_AMPLIFICATION

            # Features POI (simplificado, usando 0s por ahora)
            poi_features = np.zeros(20)

            # Combinar todo
            extended_embedding = np.concatenate([
                text_embedding,
                numerical_features,
                geo_features,
                poi_features
            ])

            # Eliminar el documento antiguo
            collection.delete(ids=[id_])

            # Añadir con embedding corregido
            collection.add(
                embeddings=[extended_embedding.tolist()],
                documents=[document],
                metadatas=[meta],
                ids=[id_]
            )

            updated_count += 1
            print(f"    ✅ Actualizado: {meta.get('title', 'N/A')[:50]}")

    print(f"\n✅ Actualizadas {updated_count} propiedades")
    print("\n🎉 Corrección completada exitosamente")

if __name__ == "__main__":
    fix_coordinates()