"""
Aplicación CLI para búsqueda de propiedades con geo-embeddings.

Uso:
    python apps/cli_app.py
"""

import os
import shutil
import sys
from pathlib import Path

import pandas as pd

# Añadir directorio raíz al path para imports
ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.core.config import Config
from src.core.data_processor import DataProcessor
from src.core.database_manager import DatabaseManager
from src.core.embeddings_manager import EmbeddingsManager
from src.core.query_enhancer import QueryEnhancer
from src.utils.search_engine import PropertySearchEngine
from src.utils import query_processor
from src.geo.geo_search_engine import GeoSearchEngine
from src.geo.geo_enrichment import GeoEnricher
from src.geo.geo_embeddings import GeoEmbeddingsGenerator
import chromadb


class PropertySearchApp:
    def __init__(self):
        self.search_engine = PropertySearchEngine()
        self.geo_search_engine = None  # Se inicializará bajo demanda
        self.geo_collection = None  # Colección de ChromaDB para geo embeddings

    # Cargamos y procesamos CSV con separación texto/metadata
    def load_and_process_data(self, csv_file):
        print("<<CARGANDO Y PROCESANDO DATOS>>")
        print("=" * 50)

        df = pd.read_csv(csv_file)
        print(f"Archivo cargado: {csv_file}")

        df_clean = DataProcessor.clean_dataframe(df)

        # Generar SOLO textos descriptivos para embeddings
        print("Generando textos descriptivos (solo texto)...")
        descriptive_texts = df_clean.apply(
            DataProcessor.build_descriptive_text, axis=1
        ).tolist()

        # Generar metadata estructurada separada
        print("Extrayendo metadata estructurada (numérica/categórica)...")
        structured_metadata = df_clean.apply(
            DataProcessor.build_structured_metadata, axis=1
        ).tolist()

        print(f"Ejemplo de texto descriptivo:\n{descriptive_texts[0][:200]}...")
        print(
            f"\nEjemplo de metadata estructurada:\n{list(structured_metadata[0].keys())}"
        )

        # ============================================================================
        # NUEVO: Generar embeddings HÍBRIDOS (semántico + numérico)
        # ============================================================================
        embeddings_manager = EmbeddingsManager()
        embeddings = embeddings_manager.generate_hybrid_embeddings_batch(
            descriptive_texts,
            structured_metadata,  # ← Ahora pasamos también la metadata
            use_large_model=True,
        )

        # ============================================================================
        # CÓDIGO ANTERIOR: Embeddings solo semánticos (comentado)
        # ============================================================================
        # embeddings_manager = EmbeddingsManager()
        # embeddings = embeddings_manager.generate_embeddings_batch(
        #     descriptive_texts, use_large_model=True
        # )

        # Guardar en bbdd
        db_manager = DatabaseManager()
        db_manager.add_properties_to_db(
            df_clean, descriptive_texts, embeddings, structured_metadata
        )

        print("Datos procesados y guardados correctamente. [OK]")

    # Función para mostrar estadísticas de la bbdd
    # TODO: Terminar analisis estadístico
    def show_stats(self):
        stats = self.search_engine.db_manager.get_collection_stats()
        print(f"Total de propiedades: {stats['total_properties']}")

        if stats["sample_data"]:
            print("\nMestra de propiedades:")
            for i, meta in enumerate(stats["sample_data"]):
                print(
                    f"{i + 1}. {meta['city']} - {meta['rooms']} hab. - {meta['price']}"
                )

    # Busqueda interactiva
    def search_interactive(self):
        print("\n<<BÚSQUEDA INTERACTIVA>>")
        print("=" * 30)
        print("Ejemplos: 'piso barato barcelona', 'flat chip madrid'")
        print("Escribe 'salir' para terminar\n")

        while True:
            query = input("¿Qué propiedad buscas? ")

            if query.lower() in ["salir", "exit", "quit"]:
                print("¡Hasta luego!")
                break

            if not query.strip():
                continue

            results = self.search_engine.search(query, n_results=3)
            self.print_results(query, results)

    # Imprimir resultados de búsqueda mejorado
    def print_results(self, query, results):
        if not results:
            print(f"[KO] No se encontraron resultados para: '{query}'\n")
            return

        print(f"\nRESULTADOS PARA: '{query}'")
        print("=" * 60)

        for i, result in enumerate(results, 1):
            doc = result["document"]
            meta = result["metadata"]
            relevance = result["relevance_score"] * 100

            print(f"\nOPCIÓN {i} (Relevancia: {relevance:.1f}%)")
            print("=" * 50)

            # Extraer título del documento
            doc_lines = [line.strip() for line in doc.split("\n") if line.strip()]
            titulo = (
                doc_lines[0].replace("Propiedad: ", "") if doc_lines else "Sin título"
            )
            print(f"{titulo}")

            # Información clave de metadata
            print("\nINFORMACIÓN PRINCIPAL:")
            precio = meta.get("precio", "Consultar")
            if isinstance(precio, (int, float)):
                precio = f"{precio:,.0f}€"

            habitaciones = meta.get("Habitaciones", "N/A")
            banos = meta.get("Baños", "N/A")
            metros = meta.get("metros", "N/A")
            if isinstance(metros, (int, float)):
                metros = f"{metros}m²"

            print(f"   Precio: {precio}")
            print(f"   Habitaciones: {habitaciones}")
            print(f"   Baños: {banos}")
            print(f"   Superficie: {metros}")

            # Precio por m² si está disponible
            if meta.get("precio_por_m2"):
                print(f"   Precio/m²: {meta['precio_por_m2']:.0f}€/m²")

            # Ubicación
            print(f"\nUBICACIÓN:")
            barrio = meta.get("barrio", "N/A")
            distrito = meta.get("distrito", "N/A")
            localidad = meta.get("localidad", "N/A")
            print(f"   {localidad} - {distrito} - {barrio}")

            # Características adicionales importantes
            caracteristicas_importantes = []
            if meta.get("tipo"):
                caracteristicas_importantes.append(f"Tipo: {meta['tipo']}")
            if meta.get("Planta"):
                caracteristicas_importantes.append(f"Planta: {meta['Planta']}")
            if meta.get("Ascensor") == "1":
                caracteristicas_importantes.append("Con ascensor")
            if meta.get("Exterior") == "1":
                caracteristicas_importantes.append("Exterior")
            if meta.get("Antigüedad"):
                caracteristicas_importantes.append(f"Antigüedad: {meta['Antigüedad']}")

            if caracteristicas_importantes:
                print(f"\nCARACTERÍSTICAS:")
                for caract in caracteristicas_importantes:
                    print(f"   • {caract}")

            # Descripción (solo las primeras líneas)
            descripcion_lines = [
                line for line in doc_lines if line.startswith("Descripción:")
            ]
            if descripcion_lines:
                descripcion = descripcion_lines[0].replace("Descripción: ", "")
                if len(descripcion) > 200:
                    descripcion = descripcion[:200] + "..."
                print(f"\nDESCRIPCIÓN:")
                print(f"   {descripcion}")

            # Score de completitud
            completeness = meta.get("completeness_score", 0) * 100
            print(f"\nCompletitud de datos: {completeness:.0f}%")

            # URL
            if meta.get("url"):
                print(f"\nVer detalles: {meta['url']}")

            print("-" * 50)

        print("\n")

    # Función para probar análisis LLM sin búsqueda
    def test_llm_analysis(self):
        print("\nMODO TEST - ANÁLISIS LLM")
        print("=" * 50)
        print("Prueba cómo el LLM interpreta diferentes consultas")
        print("Ejemplos: 'casa moderna familiar', 'piso barato madrid 3 habitaciones'")
        print("Escribe 'salir' para volver al menú\n")

        query_enhancer = QueryEnhancer()

        while True:
            query = input("Consulta a analizar: ")

            if query.lower() in ["salir", "exit", "quit"]:
                break

            if not query.strip():
                continue

            try:
                # Solo mostrar análisis, no hacer búsqueda
                query_enhancer.get_enhanced_query_info(query, show_analysis=True)
                print("\n" + "-" * 60)
                print("Análisis completado")
                print("-" * 60 + "\n")

            except Exception as e:
                print(f"Error en análisis: {e}\n")

    def reset_database(self):
        """Resetea la base de datos vectorial"""
        print("\nRESETEAR BASE DE DATOS")
        print("=" * 40)
        print("ADVERTENCIA: Esta acción eliminará todos los datos")

        confirm = input("¿Estás seguro? Escribe 'BORRAR' para confirmar: ")

        if confirm == "BORRAR":
            try:
                # Resetear la base de datos usando el DatabaseManager
                db_manager = DatabaseManager()
                db_manager.reset_database()
                print("Base de datos reseteada correctamente")
            except Exception as e:
                print(f"Error al resetear base de datos: {e}")
        else:
            print("Operación cancelada")

    def initialize_geo_search(self):
        """Inicializa el motor de búsqueda geográfica"""
        if self.geo_search_engine is None:
            try:
                embeddings_manager = EmbeddingsManager()
                self.geo_search_engine = GeoSearchEngine(embeddings_manager)

                # Conectar a la colección de geo embeddings
                client = chromadb.PersistentClient(path=Config.CHROMADB_PATH)
                try:
                    self.geo_collection = client.get_collection("pisos_geo")
                    print(f"Colección 'pisos_geo' cargada: {self.geo_collection.count()} propiedades")
                except Exception:
                    print("ADVERTENCIA: No se encontró la colección 'pisos_geo'")
                    print("Ejecuta primero el pipeline de geo embeddings:")
                    print("  python example_geo_pipeline.py --sample-size 1000 --radius 500")
                    return False

                return True
            except Exception as e:
                print(f"Error al inicializar búsqueda geográfica: {e}")
                return False
        return True

    def search_geo_interactive(self):
        """Búsqueda interactiva con geolocalización y POIs"""
        print("\n<<BÚSQUEDA CON GEO-EMBEDDING>>")
        print("=" * 50)
        print("Esta búsqueda combina:")
        print("  • Búsqueda semántica tradicional")
        print("  • Geolocalización y proximidad")
        print("  • Puntos de interés cercanos (POIs)")
        print("\nEjemplos de consultas:")
        print("  - 'piso cerca de metro'")
        print("  - 'apartamento cerca de supermercados y parques'")
        print("  - 'piso luminoso 3 habitaciones cerca de colegio'")
        print("  - 'vivienda cerca de hospital y transporte'")
        print("\nEscribe 'salir' para volver al menú\n")

        # Inicializar si es necesario
        if not self.initialize_geo_search():
            input("\nPresiona Enter para volver al menú...")
            return

        while True:
            query = input("¿Qué propiedad buscas? ")

            if query.lower() in ["salir", "exit", "quit"]:
                print("¡Volviendo al menú principal!")
                break

            if not query.strip():
                continue

            try:
                # Detectar intención geográfica
                geo_intent = query_processor.detect_geo_intent(query)
                has_geo_intent = any(geo_intent.values())

                # Ajustar peso geográfico según la intención
                if has_geo_intent:
                    geo_weight = 0.3  # 30% peso geográfico si hay intención geo
                    print(f"\n🌍 Intención geográfica detectada: {[k for k, v in geo_intent.items() if v]}")
                else:
                    geo_weight = 0.1  # 10% peso geográfico si no hay intención explícita

                # Realizar búsqueda
                results = self.geo_search_engine.search(
                    collection=self.geo_collection,
                    query=query,
                    n_results=3,
                    geo_weight=geo_weight,
                    max_distance_km=50
                )

                self.print_geo_results(query, results)

            except Exception as e:
                print(f"Error en la búsqueda: {e}")
                import traceback
                traceback.print_exc()

    def print_geo_results(self, query, results):
        """Imprime resultados de búsqueda geográfica"""
        if not results:
            print(f"[KO] No se encontraron resultados para: '{query}'\n")
            return

        print(f"\nRESULTADOS PARA: '{query}'")
        print("=" * 80)

        for i, result in enumerate(results, 1):
            metadata = result["metadata"]
            document = result["document"]

            print(f"\n{'='*80}")
            print(f"OPCIÓN {i}")

            # Mostrar score total y componentes
            score_parts = [f"Total: {result['score']:.3f}"]
            if result['semantic_score'] > 0:
                score_parts.append(f"Semántico: {result['semantic_score']:.3f}")
            if result.get('location_score', 0) > 0:
                score_parts.append(f"Ubicación: {result.get('location_score', 0):.3f}")
            if result.get('feature_bonus', 0) > 0:
                score_parts.append(f"✓ Características: +{result.get('feature_bonus', 0):.3f}")
            if result['geo_score'] > 0:
                score_parts.append(f"POIs: {result['geo_score']:.3f}")

            print(f"Score: {' | '.join(score_parts)}")
            print("=" * 80)

            # Información básica
            if metadata.get('title'):
                print(f"\n📍 {metadata['title']}")

            # Ubicación con coordenadas
            location_parts = []
            if metadata.get('city_name'):
                location_parts.append(metadata['city_name'])
            if metadata.get('location'):
                location_parts.append(metadata['location'])

            if location_parts:
                location_str = " - ".join(location_parts)
                print(f"Ubicación: {location_str}")

            if metadata.get('lat') and metadata.get('lon') and metadata['lat'] != 'nan':
                coord_str = f"Coordenadas: {metadata['lat']}, {metadata['lon']}"
                # Añadir distancia si está disponible
                if 'distance_km' in result:
                    coord_str += f" (Distancia: {result['distance_km']:.1f} km)"
                print(coord_str)

            # Características principales
            print("\nINFORMACIÓN PRINCIPAL:")
            details = []

            if metadata.get('price_raw') and metadata['price_raw'] != 'nan':
                try:
                    precio = float(metadata['price_raw'])
                    details.append(f"Precio: {precio:,.0f}€")
                except:
                    details.append(f"Precio: {metadata['price_raw']}")

            if metadata.get('rooms') and metadata['rooms'] != 'nan':
                details.append(f"Habitaciones: {metadata['rooms']}")

            if metadata.get('bathrooms') and metadata['bathrooms'] != 'nan':
                details.append(f"Baños: {metadata['bathrooms']}")

            if metadata.get('area_m2') and metadata['area_m2'] != 'nan':
                details.append(f"Superficie: {metadata['area_m2']} m²")

            for detail in details:
                print(f"   • {detail}")

            # POIs cercanos si hay score geográfico
            if result['geo_score'] > 0 and metadata.get('poi_data') and metadata['poi_data'] != 'null':
                try:
                    import json
                    pois = json.loads(metadata['poi_data'])

                    print("\n🗺️  PUNTOS DE INTERÉS CERCANOS:")
                    poi_count = 0
                    for category, items in pois.items():
                        if items and poi_count < 5:  # Mostrar máximo 5 POIs
                            for poi in items[:2]:  # Máximo 2 por categoría
                                if poi_count >= 5:
                                    break
                                name = poi.get('name', 'Sin nombre')
                                if name != 'Sin nombre':
                                    distance = poi.get('distance', 0)
                                    category_emoji = {
                                        'transport': '🚇',
                                        'services': '🏪',
                                        'education': '🎓',
                                        'health': '🏥',
                                        'leisure': '🎾',
                                        'culture': '🎭'
                                    }.get(category, '📍')
                                    print(f"   {category_emoji} {name} ({distance:.0f}m)")
                                    poi_count += 1
                except:
                    pass

            # URL
            if metadata.get('url') and metadata['url'] != 'nan':
                print(f"\n🔗 Ver detalles: {metadata['url']}")

            print("-" * 80)

        print("\n")


def main():
    """Función principal"""
    app = PropertySearchApp()

    print("SISTEMA DE BÚSQUEDA DE PROPIEDADES")
    print("=" * 50)

    while True:
        print("\n- OPCIONES:")
        print("1. Cargar datos desde CSV")
        print("2. Ver estadísticas")
        print("3. Buscar propiedades (búsqueda semántica)")
        print("4. Buscar con GEO-EMBEDDING (geolocalización + POIs)")
        print("5. Probar análisis LLM")
        print("6. Borrar base de datos")
        print("7. Salir")

        choice = input("\nSelecciona una opción (1-7): ")

        if choice == "1":
            csv_file = input("Nombre del archivo CSV: ")
            try:
                app.load_and_process_data(csv_file)
            except Exception as e:
                print(f"[KO] Error: {e}")

        elif choice == "2":
            app.show_stats()

        elif choice == "3":
            app.search_interactive()

        elif choice == "4":
            app.search_geo_interactive()

        elif choice == "5":
            app.test_llm_analysis()

        elif choice == "6":
            app.reset_database()

        elif choice == "7":
            print("¡Hasta luego!")
            break

        else:
            print("Opción no válida...")


if __name__ == "__main__":
    main()
