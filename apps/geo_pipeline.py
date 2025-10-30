"""
Pipeline completo para generar y almacenar embeddings geográficos.

Este script ejecuta el flujo completo:
1. Cargar subset de datos de propiedades
2. Enriquecer con geocoding y POIs (Overpass API)
3. Generar embeddings extendidos (semántico + numérico + geo + POI)
4. Almacenar en ChromaDB
5. Realizar búsquedas de prueba con ranking geográfico

Uso:
    python apps/geo_pipeline.py [--sample-size 100] [--radius 500]
"""

import argparse
import sys
from pathlib import Path
import pandas as pd
import chromadb
from tqdm import tqdm

# Añadir directorio raíz al path para imports
ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR))

# Importar módulos del proyecto
from src.core.config import Config
from src.core.embeddings_manager import EmbeddingsManager
from src.geo.geo_enrichment import GeoEnricher
from src.geo.geo_embeddings import GeoEmbeddingsGenerator
from src.geo.geo_search_engine import GeoSearchEngine
from src.core.database_manager import DatabaseManager
from src.utils.city_normalizer import normalize_city_name

# Constantes de configuración
CHROMADB_PATH = Config.CHROMADB_PATH
# Usar ruta absoluta desde el directorio del script
SCRIPT_DIR = Path(__file__).parent
DATA_FILE = ROOT_DIR / "data" / "pisos_final_capitales_2000.csv"


def load_sample_data(file_path: str, sample_size: int = 100) -> pd.DataFrame:
    """
    Carga un subset de datos del CSV principal.

    Args:
        file_path: Ruta al CSV
        sample_size: Número de propiedades a cargar

    Returns:
        DataFrame con el subset
    """
    print(f"\n{'='*80}")
    print(f"PASO 1: Cargando datos")
    print(f"{'='*80}")

    print(f"Archivo: {file_path}")
    print(f"Tamaño del sample: {sample_size}")

    df = pd.read_csv(file_path)
    print(f"Total de propiedades en CSV: {len(df)}")

    # Tomar sample
    if len(df) > sample_size:
        df_sample = df.head(sample_size).copy()
        print(f"Sample seleccionado: primeras {sample_size} propiedades")
    else:
        df_sample = df.copy()
        print(f"Usando todas las propiedades disponibles: {len(df_sample)}")

    # Mostrar columnas disponibles
    print(f"\nColumnas disponibles: {list(df_sample.columns)}")

    # Verificar columnas de dirección
    address_columns = ['direccion', 'distrito', 'localidad', 'provincia', 'codigo_postal']
    available_address_cols = [col for col in address_columns if col in df_sample.columns]
    print(f"Columnas de dirección encontradas: {available_address_cols}")

    return df_sample


def enrich_with_geo_data(
    df: pd.DataFrame,
    radius_meters: int = 500
) -> pd.DataFrame:
    """
    Enriquece DataFrame con geocoding y datos de POIs.

    Args:
        df: DataFrame original
        radius_meters: Radio de búsqueda para POIs

    Returns:
        DataFrame enriquecido
    """
    print(f"\n{'='*80}")
    print(f"PASO 2: Enriquecimiento geográfico")
    print(f"{'='*80}")

    print(f"Radio de búsqueda: {radius_meters}m")
    print("\nProceso:")
    print("  1. Geocoding de direcciones (lat/lon)")
    print("  2. Consulta de POIs en OpenStreetMap")
    print("  3. Categorización y cálculo de distancias")

    enricher = GeoEnricher(
        user_agent="tfm_property_search_example",
        cache_file="./cache/geocoding_cache.json",
        poi_cache_file="./cache/poi_cache.json",
        delay_seconds=1.0,
        overpass_delay=3.0  # Delay más alto para Overpass API
    )

    enriched_df = enricher.enrich_dataframe(df, radius_meters=radius_meters)

    # Estadísticas
    successful_geocoding = enriched_df['lat'].notna().sum()
    print(f"\nResultados:")
    print(f"  Geocoding exitoso: {successful_geocoding}/{len(enriched_df)} ({successful_geocoding/len(enriched_df)*100:.1f}%)")

    if successful_geocoding > 0:
        # Contar POIs promedio
        import json
        poi_counts = []
        for poi_json in enriched_df['poi_data'].dropna():
            try:
                pois = json.loads(poi_json)
                total = sum(len(items) for items in pois.values())
                poi_counts.append(total)
            except:
                continue

        if poi_counts:
            avg_pois = sum(poi_counts) / len(poi_counts)
            print(f"  POIs promedio por propiedad: {avg_pois:.1f}")

    return enriched_df


def generate_extended_embeddings(
    df: pd.DataFrame,
    embeddings_manager: EmbeddingsManager
) -> tuple:
    """
    Genera embeddings extendidos para todas las propiedades.

    Args:
        df: DataFrame enriquecido
        embeddings_manager: Gestor de embeddings

    Returns:
        Tupla (embeddings, textos, info)
    """
    print(f"\n{'='*80}")
    print(f"PASO 3: Generación de embeddings extendidos")
    print(f"{'='*80}")

    generator = GeoEmbeddingsGenerator(embeddings_manager)

    # Mostrar información de estructura
    info = generator.get_embedding_info()
    print(f"\nEstructura de embeddings:")
    print(f"  Dimensión total: {info['total_dimension']}")
    for component, details in info['components'].items():
        print(f"  - {component.capitalize()}: {details['dimension']} dims ({details['description']})")

    print("\nGenerando embeddings...")
    embeddings, texts = generator.generate_embeddings_batch(df, batch_size=100)

    # Filtrar None values
    valid_indices = [i for i, emb in enumerate(embeddings) if emb is not None]
    valid_embeddings = [embeddings[i] for i in valid_indices]
    valid_texts = [texts[i] for i in valid_indices]
    valid_df = df.iloc[valid_indices].copy()

    print(f"\nResultados:")
    print(f"  Embeddings generados: {len(valid_embeddings)}/{len(embeddings)}")
    if valid_embeddings:
        print(f"  Dimensión de cada embedding: {len(valid_embeddings[0])}")

    return valid_embeddings, valid_texts, valid_df, info


def store_in_chromadb(
    embeddings: list,
    texts: list,
    df: pd.DataFrame,
    collection_name: str = "pisos_geo"
):
    """
    Almacena embeddings y metadatos en ChromaDB.

    Args:
        embeddings: Lista de embeddings
        texts: Lista de textos descriptivos
        df: DataFrame con metadatos
        collection_name: Nombre de la colección

    Returns:
        Colección de ChromaDB (Any type)
    """
    print(f"\n{'='*80}")
    print(f"PASO 4: Almacenamiento en ChromaDB")
    print(f"{'='*80}")

    print(f"Colección: {collection_name}")
    print(f"Ruta: {CHROMADB_PATH}")

    # Conectar a ChromaDB
    client = chromadb.PersistentClient(path=CHROMADB_PATH)

    # Eliminar colección si existe (para este ejemplo)
    try:
        client.delete_collection(collection_name)
        print(f"Colección existente '{collection_name}' eliminada")
    except:
        pass

    # Crear colección con distancia COSENO (apropiada para embeddings semánticos)
    collection = client.create_collection(
        name="pisos_geo",
        metadata={
            "description": "Propiedades con embeddings geográficos extendidos",
            "hnsw:space": "l2"  # ✅ Cambiar de "cosine" a "l2"
    }
)

    print(f"\nInsertando {len(embeddings)} documentos...")

    # Preparar datos
    ids = [f"piso_{i}" for i in range(len(embeddings))]
    metadatas = []

    for idx, row in df.iterrows():
        # Normalizar nombre de ciudad (València → Valencia, etc.)
        city_raw = str(row.get('city_name') or row.get('localidad', ''))
        city_normalized = normalize_city_name(city_raw) if city_raw else city_raw

        metadata = {
            'title': str(row.get('title') or row.get('titulo', '')),
            'location': str(row.get('location') or row.get('barrio', '')),
            'city_name': city_normalized,  # Usar ciudad normalizada
            'price_raw': str(row.get('price_raw') or row.get('precio', '')),
            'rooms': str(row.get('rooms') or row.get('Habitaciones', '')),
            'bathrooms': str(row.get('bathrooms') or row.get('Baños', '')),
            'area_m2': str(row.get('area_m2') or row.get('metros', '')),
            'url': str(row.get('url') or row.get('url_inmueble', '')),
            'lat': str(row.get('lat', '')),
            'lon': str(row.get('lon', '')),
            'poi_data': str(row.get('poi_data', ''))
        }
        metadatas.append(metadata)

    # Insertar en batch
    batch_size = 100
    for i in tqdm(range(0, len(embeddings), batch_size)):
        end_idx = min(i + batch_size, len(embeddings))

        collection.add(
            ids=ids[i:end_idx],
            embeddings=[emb.tolist() for emb in embeddings[i:end_idx]],
            documents=texts[i:end_idx],
            metadatas=metadatas[i:end_idx]
        )

    print(f"\nAlmacenamiento completado!")
    print(f"  Total documentos: {collection.count()}")

    return collection


def test_geo_searches(
    collection,
    embeddings_manager: EmbeddingsManager
):
    """
    Realiza búsquedas de ejemplo con ranking geográfico.

    Args:
        collection: Colección de ChromaDB
        embeddings_manager: Gestor de embeddings
    """
    print(f"\n{'='*80}")
    print(f"PASO 5: Búsquedas de ejemplo")
    print(f"{'='*80}")

    search_engine = GeoSearchEngine(embeddings_manager)

    # Queries de ejemplo
    test_queries = [
        ("piso cerca de metro", 0.4),  # Alta importancia geográfica
        ("apartamento luminoso 3 habitaciones", 0.1),  # Baja importancia geográfica
        ("piso con supermercados y parques cerca", 0.3),  # Media importancia geográfica
        ("vivienda cerca de hospital y colegio", 0.35),  # Media-alta importancia geográfica
    ]

    for query, geo_weight in test_queries:
        print(f"\n{'='*80}")
        print(f"Query: '{query}'")
        print(f"Peso geográfico: {geo_weight}")
        print(f"{'='*80}")

        search_engine.search_and_display_geo(
            collection=collection,
            query=query,
            n_results=5,
            geo_weight=geo_weight
        )

        print("\n" + "="*80)
        input("Presiona Enter para la siguiente query...")


def main():
    """Función principal del pipeline."""
    parser = argparse.ArgumentParser(
        description="Pipeline de embeddings geográficos para búsqueda de propiedades"
    )
    parser.add_argument(
        '--sample-size',
        type=int,
        default=100,
        help='Número de propiedades a procesar (default: 100)'
    )
    parser.add_argument(
        '--radius',
        type=int,
        default=500,
        help='Radio de búsqueda de POIs en metros (default: 500)'
    )
    parser.add_argument(
        '--skip-enrichment',
        action='store_true',
        help='Saltar enriquecimiento geográfico (usar datos existentes)'
    )
    parser.add_argument(
        '--collection-name',
        type=str,
        default='pisos_geo',
        help='Nombre de la colección en ChromaDB (default: pisos_geo)'
    )

    args = parser.parse_args()

    print("="*80)
    print("PIPELINE DE EMBEDDINGS GEOGRÁFICOS")
    print("="*80)
    print(f"\nConfiguración:")
    print(f"  Sample size: {args.sample_size}")
    print(f"  Radio POIs: {args.radius}m")
    print(f"  Colección: {args.collection_name}")
    print(f"  Archivo datos: {DATA_FILE}")

    try:
        # Verificar que existe el archivo de datos
        if not Path(DATA_FILE).exists():
            print(f"\nERROR: No se encuentra el archivo {DATA_FILE}")
            print("Por favor, verifica la ruta en src/config.py")
            sys.exit(1)

        # Paso 1: Cargar datos
        df = load_sample_data(DATA_FILE, args.sample_size)

        # Paso 2: Enriquecimiento geográfico
        if not args.skip_enrichment:
            enriched_df = enrich_with_geo_data(df, args.radius)

            # Guardar datos enriquecidos para reutilización
            output_file = f"./data/enriched_sample_{args.sample_size}.csv"
            enriched_df.to_csv(output_file, index=False)
            print(f"\nDatos enriquecidos guardados en: {output_file}")
        else:
            print("\nSaltando enriquecimiento (usando datos existentes)")
            enriched_file = f"./data/enriched_sample_{args.sample_size}.csv"
            if Path(enriched_file).exists():
                enriched_df = pd.read_csv(enriched_file)
                print(f"Datos cargados desde: {enriched_file}")
            else:
                print(f"ERROR: No se encuentra {enriched_file}")
                sys.exit(1)

        # Paso 3: Inicializar EmbeddingsManager
        embeddings_manager = EmbeddingsManager()

        # Paso 4: Generar embeddings extendidos
        embeddings, texts, valid_df, emb_info = generate_extended_embeddings(
            enriched_df,
            embeddings_manager
        )

        if not embeddings:
            print("\nERROR: No se pudieron generar embeddings")
            sys.exit(1)

        # Paso 5: Almacenar en ChromaDB
        collection = store_in_chromadb(
            embeddings,
            texts,
            valid_df,
            args.collection_name
        )

        # Paso 6: Búsquedas de ejemplo
        print("\n¿Deseas ejecutar búsquedas de ejemplo? (s/n): ", end='')
        response = input().strip().lower()

        if response in ['s', 'si', 'y', 'yes']:
            test_geo_searches(collection, embeddings_manager)
        else:
            print("\nBúsquedas omitidas.")

        print(f"\n{'='*80}")
        print("PIPELINE COMPLETADO EXITOSAMENTE")
        print(f"{'='*80}")
        print(f"\nColección '{args.collection_name}' lista para usar.")
        print(f"Puedes realizar búsquedas usando GeoSearchEngine.")
        print(f"\nEjemplo de código:")
        print(f"""
from src.embeddings_manager import EmbeddingsManager
from src.geo_search_engine import GeoSearchEngine
import chromadb

# Conectar a ChromaDB
client = chromadb.PersistentClient(path='{CHROMADB_PATH}')
collection = client.get_collection('{args.collection_name}')

# Inicializar motor de búsqueda
embeddings_manager = EmbeddingsManager()
search_engine = GeoSearchEngine(embeddings_manager)

# Realizar búsqueda
results = search_engine.search_with_geo_ranking(
    collection=collection,
    query='piso cerca de metro',
    n_results=5,
    geo_weight=0.3
)
""")

    except KeyboardInterrupt:
        print("\n\nProceso interrumpido por el usuario.")
        sys.exit(0)

    except Exception as e:
        print(f"\n\nERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
