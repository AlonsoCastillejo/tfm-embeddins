"""
Script para comparar búsqueda semántica pura vs búsqueda con ranking geográfico.

Uso:
    python compare_geo_vs_semantic.py --query "piso cerca de metro"
"""

import argparse
import chromadb
from src.embeddings_manager import EmbeddingsManager
from src.geo_search_engine import GeoSearchEngine


def compare_search(collection, search_engine, query: str, n_results: int = 5):
    """
    Compara resultados con diferentes pesos geográficos.

    Args:
        collection: Colección de ChromaDB
        search_engine: Motor de búsqueda
        query: Query del usuario
        n_results: Número de resultados
    """
    print("\n" + "="*80)
    print(f"COMPARACIÓN DE BÚSQUEDA: '{query}'")
    print("="*80)

    # Configuraciones a comparar
    configs = [
        ("Semántica Pura (geo=0.0)", 0.0),
        ("Balance Bajo (geo=0.2)", 0.2),
        ("Balance Moderado (geo=0.3)", 0.3),
        ("Balance Alto (geo=0.5)", 0.5),
        ("Geográfica Pura (geo=1.0)", 1.0),
    ]

    all_results = {}

    # Ejecutar búsquedas
    for config_name, geo_weight in configs:
        print(f"\n🔍 Ejecutando: {config_name}...")
        results = search_engine.search_with_geo_ranking(
            collection=collection,
            query=query,
            n_results=n_results,
            geo_weight=geo_weight
        )
        all_results[config_name] = results

    # Mostrar comparación
    print("\n" + "="*80)
    print("RESULTADOS COMPARADOS")
    print("="*80)

    for i in range(n_results):
        print(f"\n{'─'*80}")
        print(f"POSICIÓN {i+1}")
        print(f"{'─'*80}")

        for config_name, results in all_results.items():
            if i < len(results):
                result = results[i]
                metadata = result['metadata']

                # Información resumida
                title = metadata.get('title', 'Sin título')[:50]
                location = metadata.get('location', 'N/A')
                city = metadata.get('city_name', 'N/A')

                # Scores
                score = result['score']
                sem_score = result['semantic_score']
                geo_score = result['geo_score']

                print(f"\n{config_name}:")
                print(f"  📊 Scores: Total={score:.3f} | Sem={sem_score:.3f} | Geo={geo_score:.3f}")
                print(f"  🏠 {title}")
                print(f"  📍 {location}, {city}")

                # POIs destacados si hay score geográfico alto
                if geo_score > 0.3 and metadata.get('poi_data'):
                    import json
                    try:
                        pois = json.loads(metadata['poi_data'])
                        poi_summary = []
                        for category, items in pois.items():
                            if items:
                                closest = items[0]
                                if closest['name'] != 'Sin nombre':
                                    dist = closest['distance']
                                    dist_str = f"{dist:.0f}m" if dist < 1000 else f"{dist/1000:.1f}km"
                                    poi_summary.append(f"{closest['name']} ({dist_str})")
                        if poi_summary:
                            print(f"  🗺️  POIs: {', '.join(poi_summary[:3])}")
                    except:
                        pass

    # Análisis de cambios en el ranking
    print("\n" + "="*80)
    print("ANÁLISIS DE RANKING")
    print("="*80)

    sem_ids = [r['id'] for r in all_results["Semántica Pura (geo=0.0)"]]
    geo_ids = [r['id'] for r in all_results["Geográfica Pura (geo=1.0)"]]

    # Propiedades que subieron/bajaron
    print("\n📈 Propiedades que subieron con peso geográfico:")
    for i, prop_id in enumerate(geo_ids[:3]):
        if prop_id in sem_ids:
            old_pos = sem_ids.index(prop_id) + 1
            new_pos = i + 1
            if new_pos < old_pos:
                # Buscar metadata
                result = next((r for r in all_results["Geográfica Pura (geo=1.0)"] if r['id'] == prop_id), None)
                if result:
                    title = result['metadata'].get('title', 'Sin título')[:60]
                    print(f"  • Pos {old_pos} → {new_pos}: {title}")

    print("\n📉 Propiedades que bajaron con peso geográfico:")
    for i, prop_id in enumerate(sem_ids[:3]):
        if prop_id in geo_ids:
            old_pos = i + 1
            new_pos = geo_ids.index(prop_id) + 1
            if new_pos > old_pos:
                result = next((r for r in all_results["Semántica Pura (geo=0.0)"] if r['id'] == prop_id), None)
                if result:
                    title = result['metadata'].get('title', 'Sin título')[:60]
                    print(f"  • Pos {old_pos} → {new_pos}: {title}")

    # Nuevas propiedades que aparecen con geo
    print("\n✨ Nuevas propiedades en top 5 con peso geográfico:")
    new_props = [prop_id for prop_id in geo_ids[:5] if prop_id not in sem_ids[:5]]
    for prop_id in new_props:
        result = next((r for r in all_results["Geográfica Pura (geo=1.0)"] if r['id'] == prop_id), None)
        if result:
            title = result['metadata'].get('title', 'Sin título')[:60]
            geo_score = result['geo_score']
            print(f"  • {title} (geo_score: {geo_score:.3f})")


def main():
    parser = argparse.ArgumentParser(
        description="Compara búsqueda semántica vs geográfica"
    )
    parser.add_argument(
        '--collection',
        type=str,
        default='pisos_geo',
        help='Nombre de la colección en ChromaDB'
    )
    parser.add_argument(
        '--query',
        type=str,
        required=True,
        help='Query para comparar'
    )
    parser.add_argument(
        '--n-results',
        type=int,
        default=5,
        help='Número de resultados a comparar'
    )

    args = parser.parse_args()

    # Conectar a ChromaDB
    print("\n📦 Conectando a ChromaDB...")
    try:
        from src.config import Config
        client = chromadb.PersistentClient(path=Config.CHROMADB_PATH)
        collection = client.get_collection(args.collection)
        print(f"✅ Colección cargada: {collection.count()} documentos")
    except Exception as e:
        print(f"❌ Error: {e}")
        return

    # Inicializar motor de búsqueda
    print("\n🔧 Inicializando motor de búsqueda...")
    embeddings_manager = EmbeddingsManager()
    search_engine = GeoSearchEngine(embeddings_manager)
    print("✅ Listo")

    # Comparar
    compare_search(collection, search_engine, args.query, args.n_results)

    print("\n" + "="*80 + "\n")


if __name__ == "__main__":
    main()
