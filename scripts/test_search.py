"""
Script de prueba para el sistema de búsqueda geográfica.

Uso:
    python scripts/test_search.py
    python scripts/test_search.py --query "piso cerca de metro" --n-results 5
"""

import argparse
import sys
from pathlib import Path
import chromadb

# Añadir directorio raíz al path para imports
ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.core.embeddings_manager import EmbeddingsManager
from src.geo.geo_search_engine import GeoSearchEngine


def display_result(result: dict, index: int):
    """Muestra un resultado formateado."""
    print(f"\n{'='*80}")
    print(f"RESULTADO {index}")
    print(f"{'='*80}")

    metadata = result['metadata']

    # Scores
    print(f"\n📊 SCORES:")
    print(f"   Score Total:     {result['score']:.4f}")
    print(f"   Score Semántico: {result['semantic_score']:.4f}")
    print(f"   Score Relevancia: {result['relevance_score']:.4f}")
    print(f"   Score Ubicación: {result.get('location_score', 0):.4f}")
    print(f"   Score Geográfico (POIs): {result['geo_score']:.4f}")
    print(f"   Distancia vectorial: {result['distance']:.4f}")

    # Distancia geográfica real si está disponible
    if 'distance_km' in result:
        print(f"   Distancia real:  {result['distance_km']:.1f} km")

    # Información básica
    print(f"\n🏠 PROPIEDAD:")
    if metadata.get('title'):
        print(f"   Título: {metadata['title']}")

    # Ubicación
    print(f"\n📍 UBICACIÓN:")
    if metadata.get('location'):
        print(f"   Zona: {metadata['location']}")
    if metadata.get('city_name'):
        print(f"   Ciudad: {metadata['city_name']}")
    if metadata.get('lat') and metadata.get('lon'):
        try:
            lat = float(metadata['lat'])
            lon = float(metadata['lon'])
            print(f"   Coordenadas: {lat:.6f}, {lon:.6f}")
            print(f"   Google Maps: https://www.google.com/maps?q={lat},{lon}")
        except:
            pass

    # Características
    print(f"\n🔑 CARACTERÍSTICAS:")
    details = []
    if metadata.get('rooms'):
        details.append(f"   🛏️  Habitaciones: {metadata['rooms']}")
    if metadata.get('bathrooms'):
        details.append(f"   🚿 Baños: {metadata['bathrooms']}")
    if metadata.get('area_m2'):
        details.append(f"   📐 Área: {metadata['area_m2']} m²")
    if metadata.get('price_raw'):
        details.append(f"   💰 Precio: {metadata['price_raw']} €")

    for detail in details:
        print(detail)

    # POIs destacados (si hay score geográfico)
    if result['geo_score'] > 0 and metadata.get('poi_data'):
        import json
        try:
            pois = json.loads(metadata['poi_data'])
            print(f"\n🗺️  PUNTOS DE INTERÉS CERCANOS:")

            # Traducir categorías
            category_names = {
                'transport': '🚇 Transporte',
                'services': '🛒 Servicios',
                'education': '🎓 Educación',
                'health': '🏥 Salud',
                'leisure': '⚽ Ocio',
                'culture': '🎭 Cultura'
            }

            poi_count = 0
            for category, items in pois.items():
                if items and poi_count < 8:  # Mostrar máximo 8 POIs
                    cat_name = category_names.get(category, category)
                    # Mostrar los 2 más cercanos de cada categoría
                    for poi in items[:2]:
                        if poi['name'] != 'Sin nombre':
                            distance_m = poi['distance']
                            if distance_m < 1000:
                                dist_str = f"{distance_m:.0f}m"
                            else:
                                dist_str = f"{distance_m/1000:.1f}km"
                            print(f"   {cat_name}: {poi['name']} ({dist_str})")
                            poi_count += 1
                            if poi_count >= 8:
                                break
        except:
            pass

    # URL
    if metadata.get('url'):
        print(f"\n🔗 URL: {metadata['url']}")

    print(f"\n{'='*80}\n")


def interactive_search(collection, search_engine):
    """Modo interactivo de búsqueda."""
    print("\n" + "="*80)
    print("MODO INTERACTIVO - BÚSQUEDA GEOGRÁFICA")
    print("="*80)
    print("\nEscribe 'salir' para terminar")
    print("\nEjemplos de queries:")
    print("  - piso cerca de metro")
    print("  - apartamento 3 habitaciones con supermercados cerca")
    print("  - vivienda cerca de hospital y colegio")
    print("  - piso luminoso con parques próximos")
    print("  - apartamento moderno cerca de transporte")

    while True:
        print("\n" + "-"*80)
        query = input("\n🔍 Query: ").strip()

        if not query:
            continue

        if query.lower() in ['salir', 'exit', 'quit', 'q']:
            print("\n¡Hasta luego!")
            break

        # Pedir peso geográfico
        print("\n¿Qué importancia tiene la ubicación? (0.0-1.0, default 0.3):")
        print("  0.0 = Solo búsqueda semántica")
        print("  0.3 = Balance moderado (recomendado)")
        print("  0.5 = Balance 50/50")
        print("  1.0 = Solo ranking geográfico")

        geo_weight_input = input("Peso geográfico [0.3]: ").strip()

        try:
            geo_weight = float(geo_weight_input) if geo_weight_input else 0.3
            geo_weight = max(0.0, min(1.0, geo_weight))  # Limitar a [0, 1]
        except ValueError:
            geo_weight = 0.3
            print(f"Valor inválido, usando default: {geo_weight}")

        # Número de resultados
        n_results_input = input("Número de resultados [5]: ").strip()
        try:
            n_results = int(n_results_input) if n_results_input else 5
            n_results = max(1, min(20, n_results))  # Limitar a [1, 20]
        except ValueError:
            n_results = 5

        print(f"\n🔎 Buscando '{query}' (peso geo: {geo_weight}, resultados: {n_results})...\n")

        # Realizar búsqueda
        results = search_engine.search(
            collection=collection,
            query=query,
            n_results=n_results,
            geo_weight=geo_weight
        )

        if not results:
            print("❌ No se encontraron resultados.")
            continue

        # Mostrar resultados
        print(f"\n✅ Se encontraron {len(results)} resultados:")

        for i, result in enumerate(results, 1):
            display_result(result, i)

        # Opción de ver más detalles
        print("\n" + "-"*80)
        print("Opciones:")
        print("  [Enter] = Nueva búsqueda")
        print("  [número] = Ver más detalles del resultado")
        print("  'salir' = Terminar")

        option = input("\nOpción: ").strip()

        if option.lower() in ['salir', 'exit', 'quit', 'q']:
            print("\n¡Hasta luego!")
            break

        if option.isdigit():
            idx = int(option) - 1
            if 0 <= idx < len(results):
                # Mostrar documento completo
                print("\n" + "="*80)
                print("DOCUMENTO COMPLETO")
                print("="*80)
                print(results[idx]['document'])
                print("="*80)
                input("\nPresiona Enter para continuar...")


def predefined_search(collection, search_engine, query, n_results, geo_weight, max_distance=None):
    """Búsqueda con query predefinida."""
    print("\n" + "="*80)
    print(f"BÚSQUEDA: '{query}'")
    print(f"Peso geográfico: {geo_weight}")
    print(f"Resultados solicitados: {n_results}")
    if max_distance:
        print(f"Distancia máxima: {max_distance} km")
    print("="*80)

    results = search_engine.search(
        collection=collection,
        query=query,
        n_results=n_results,
        geo_weight=geo_weight,
        max_distance_km=max_distance
    )

    if not results:
        print("\n❌ No se encontraron resultados.")
        return

    print(f"\n✅ Se encontraron {len(results)} resultados:")

    for i, result in enumerate(results, 1):
        display_result(result, i)


def test_examples(collection, search_engine):
    """Ejecuta búsquedas de ejemplo."""
    print("\n" + "="*80)
    print("EJEMPLOS DE BÚSQUEDA")
    print("="*80)

    examples = [
        ("piso cerca de metro", 0.4, 3),
        ("apartamento luminoso 3 habitaciones", 0.1, 3),
        ("vivienda cerca de hospital y colegio", 0.35, 3),
    ]

    for query, geo_weight, n_results in examples:
        input(f"\nPresiona Enter para buscar: '{query}'...")
        predefined_search(collection, search_engine, query, n_results, geo_weight)


def main():
    parser = argparse.ArgumentParser(
        description="Prueba el sistema de búsqueda geográfica"
    )
    parser.add_argument(
        '--collection',
        type=str,
        default='pisos_geo',
        help='Nombre de la colección en ChromaDB (default: pisos_geo)'
    )
    parser.add_argument(
        '--query',
        type=str,
        help='Query predefinida (modo no interactivo)'
    )
    parser.add_argument(
        '--n-results',
        type=int,
        default=5,
        help='Número de resultados (default: 5)'
    )
    parser.add_argument(
        '--geo-weight',
        type=float,
        default=0.3,
        help='Peso del score geográfico 0-1 (default: 0.3)'
    )
    parser.add_argument(
        '--max-distance',
        type=float,
        default=50,
        help='Distancia máxima en km (default: 50, None para sin filtro)'
    )
    parser.add_argument(
        '--examples',
        action='store_true',
        help='Ejecutar búsquedas de ejemplo'
    )

    args = parser.parse_args()

    # Conectar a ChromaDB
    print("\n📦 Conectando a ChromaDB...")
    try:
        from src.core.config import Config
        client = chromadb.PersistentClient(path=Config.CHROMADB_PATH)
        collection = client.get_collection(args.collection)
        print(f"✅ Colección '{args.collection}' cargada ({collection.count()} documentos)")
    except Exception as e:
        print(f"❌ Error al cargar la colección: {e}")
        print("\nAsegúrate de que:")
        print(f"  1. La colección '{args.collection}' existe")
        print("  2. Has ejecutado example_geo_pipeline.py primero")
        return

    # Inicializar motor de búsqueda
    print("\n🔧 Inicializando motor de búsqueda...")
    embeddings_manager = EmbeddingsManager()
    search_engine = GeoSearchEngine(embeddings_manager)
    print("✅ Motor de búsqueda listo")

    # Modo de operación
    if args.examples:
        # Ejecutar ejemplos
        test_examples(collection, search_engine)
    elif args.query:
        # Búsqueda predefinida
        predefined_search(
            collection,
            search_engine,
            args.query,
            args.n_results,
            args.geo_weight,
            args.max_distance
        )
    else:
        # Modo interactivo
        interactive_search(collection, search_engine)


if __name__ == "__main__":
    main()
