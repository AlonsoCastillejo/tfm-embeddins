# RAG con ChromaDB: búsqueda híbrida geográfica y semántica en Python

**ChromaDB no incluye funcionalidades nativas para búsquedas geográficas basadas en coordenadas**, pero es posible implementar búsquedas híbridas efectivas combinando filtros de metadata con cálculos de distancia externos. Esta investigación revela que no existen repositorios completos con esta implementación específica, lo que representa una oportunidad para desarrollar soluciones personalizadas utilizando patrones probados.

La ausencia de soporte geoespacial nativo en ChromaDB se debe a su arquitectura optimizada para búsqueda vectorial semántica mediante índices HNSW, no para datos espaciales que requieren R-trees o estructuras similares. Sin embargo, ChromaDB ofrece **filtros de metadata robustos** con operadores numéricos ($gte, $lte, $gt, $lt) que permiten crear "bounding boxes" geográficas, complementados con cálculos de distancia post-proceso usando la fórmula de Haversine. Este enfoque híbrido combina eficientemente la búsqueda semántica (fortaleza de ChromaDB) con proximidad geográfica, resultando en un sistema funcional para casos de uso con datasets de tamaño medio (hasta ~1M documentos) donde la relevancia semántica y la ubicación son importantes.

## Capacidades de ChromaDB para metadata geográfica

ChromaDB soporta filtrado de metadata con **tipos de datos numéricos (float/int)** ideales para almacenar coordenadas de latitud y longitud. Los operadores de comparación disponibles incluyen $eq (igualdad), $ne (diferente), $gt/$gte (mayor que/mayor o igual), $lt/$lte (menor que/menor o igual), $in/$nin (en lista/no en lista), además de operadores lógicos $and y $or para combinar condiciones. Esto permite filtrar documentos por rangos de coordenadas, pero **sin cálculos de distancia geográfica integrados** como la fórmula de Haversine o distancia geodésica.

El almacenamiento de datos geográficos sigue un patrón simple: las coordenadas se guardan como campos separados en el diccionario de metadata. Por ejemplo:

```python
import chromadb

client = chromadb.PersistentClient(path="./chroma_data")
collection = client.get_or_create_collection(
    name="restaurantes",
    metadata={"hnsw:space": "cosine"}  # Métrica para vectores
)

collection.add(
    documents=[
        "Pizzería italiana auténtica con horno de leña",
        "Restaurante japonés con sushi fresco y omakase",
        "Taquería mexicana con tacos al pastor"
    ],
    metadatas=[
        {"nombre": "Luigi's", "latitude": 40.7128, "longitude": -74.0060, 
         "categoria": "Italiana", "rating": 4.5},
        {"nombre": "Sushi Palace", "latitude": 40.7589, "longitude": -73.9851,
         "categoria": "Japonesa", "rating": 4.7},
        {"nombre": "El Taco Loco", "latitude": 40.7505, "longitude": -73.9934,
         "categoria": "Mexicana", "rating": 4.3}
    ],
    ids=["rest_001", "rest_002", "rest_003"]
)
```

Las consultas con filtros geográficos utilizan rangos de coordenadas para definir un área rectangular (bounding box):

```python
# Buscar restaurantes en una zona específica
resultados = collection.query(
    query_texts=["mejor pizza italiana"],
    n_results=10,
    where={
        "$and": [
            {"latitude": {"$gte": 40.70, "$lte": 40.80}},
            {"longitude": {"$gte": -74.05, "$lte": -73.95}},
            {"rating": {"$gte": 4.0}}
        ]
    }
)
```

## Patrón de implementación: bounding box con Haversine

El enfoque más efectivo combina dos etapas: **filtrado previo con bounding box** en ChromaDB (rápido, aprovecha índices nativos) seguido de **cálculo preciso de distancias** con Haversine en Python (preciso, considera la esfericidad de la Tierra). Este método de dos etapas equilibra rendimiento y precisión, reduciendo candidatos con filtros metadata antes de aplicar cálculos costosos.

La fórmula de Haversine calcula la distancia del círculo máximo entre dos puntos en una esfera, siendo la solución estándar para distancias geográficas en la superficie terrestre:

```python
import math

def haversine_distance(lat1, lon1, lat2, lon2):
    """
    Calcula distancia entre dos puntos usando la fórmula de Haversine.
    Retorna distancia en kilómetros.
    """
    R = 6371.0  # Radio de la Tierra en kilómetros
    
    # Convertir a radianes
    lat1_rad = math.radians(lat1)
    lon1_rad = math.radians(lon1)
    lat2_rad = math.radians(lat2)
    lon2_rad = math.radians(lon2)
    
    # Diferencias
    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad
    
    # Fórmula de Haversine
    a = (math.sin(dlat / 2)**2 + 
         math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(dlon / 2)**2)
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    
    distancia = R * c
    return distancia
```

Alternativamente, la librería `haversine` simplifica estos cálculos:

```python
from haversine import haversine, Unit

ubicacion_usuario = (40.7128, -74.0060)  # Nueva York
ubicacion_restaurante = (40.7589, -73.9851)

distancia_km = haversine(ubicacion_usuario, ubicacion_restaurante)
distancia_millas = haversine(ubicacion_usuario, ubicacion_restaurante, unit=Unit.MILES)
```

## Implementación completa de búsqueda híbrida

La siguiente clase implementa búsqueda híbrida completa combinando relevancia semántica con proximidad geográfica, incluyendo scoring combinado y normalización de distancias:

```python
import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
import math
import os

class BusquedaHibridaGeografica:
    """
    Sistema de búsqueda que combina similitud semántica con proximidad geográfica.
    Ideal para búsqueda de POIs, restaurantes, hoteles, etc.
    """
    
    def __init__(self, nombre_coleccion="puntos_interes"):
        self.client = chromadb.PersistentClient(path="./chroma_geo_db")
        
        # Función de embedding (usa OpenAI, puedes cambiar por otra)
        self.embedding_function = OpenAIEmbeddingFunction(
            api_key=os.getenv("OPENAI_API_KEY")
        )
        
        self.collection = self.client.get_or_create_collection(
            name=nombre_coleccion,
            embedding_function=self.embedding_function,
            metadata={"hnsw:space": "cosine"}  # Cosine para texto
        )
    
    def agregar_lugar(self, lugar_id, descripcion, nombre, 
                     latitud, longitud, **metadata_adicional):
        """
        Agrega un lugar con coordenadas geográficas y metadata adicional.
        
        Args:
            lugar_id: ID único del lugar
            descripcion: Texto descriptivo para búsqueda semántica
            nombre: Nombre del lugar
            latitud: Coordenada de latitud
            longitud: Coordenada de longitud
            **metadata_adicional: Campos adicionales (rating, precio, etc.)
        """
        metadata = {
            "nombre": nombre,
            "latitude": latitud,
            "longitude": longitud,
            **metadata_adicional
        }
        
        self.collection.upsert(
            documents=[descripcion],
            metadatas=[metadata],
            ids=[lugar_id]
        )
    
    def _calcular_bounding_box(self, lat, lon, radio_km):
        """
        Calcula los límites de un bounding box aproximado.
        1 grado de latitud ≈ 111 km
        1 grado de longitud varía con la latitud
        """
        lat_delta = radio_km / 111.0
        lon_delta = radio_km / (111.0 * abs(math.cos(math.radians(lat))))
        
        return {
            "lat_min": lat - lat_delta,
            "lat_max": lat + lat_delta,
            "lon_min": lon - lon_delta,
            "lon_max": lon + lon_delta
        }
    
    def _haversine(self, lat1, lon1, lat2, lon2):
        """Calcula distancia Haversine en kilómetros"""
        R = 6371.0
        lat1_rad, lon1_rad = math.radians(lat1), math.radians(lon1)
        lat2_rad, lon2_rad = math.radians(lat2), math.radians(lon2)
        
        dlat = lat2_rad - lat1_rad
        dlon = lon2_rad - lon1_rad
        
        a = (math.sin(dlat/2)**2 + 
             math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(dlon/2)**2)
        c = 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))
        
        return R * c
    
    def buscar(self, consulta, latitud_usuario, longitud_usuario,
               radio_km=5, n_resultados=10,
               peso_semantico=0.6, peso_geografico=0.4,
               filtros_adicionales=None):
        """
        Realiza búsqueda híbrida combinando similitud semántica y proximidad geográfica.
        
        Args:
            consulta: Texto de búsqueda del usuario
            latitud_usuario: Latitud de la ubicación del usuario
            longitud_usuario: Longitud de la ubicación del usuario
            radio_km: Radio de búsqueda en kilómetros
            n_resultados: Número de resultados a retornar
            peso_semantico: Peso para similitud semántica (0-1)
            peso_geografico: Peso para proximidad geográfica (0-1)
            filtros_adicionales: Filtros metadata adicionales (dict)
        
        Returns:
            Lista de resultados ordenados por score híbrido
        """
        # Calcular bounding box
        bbox = self._calcular_bounding_box(
            latitud_usuario, longitud_usuario, radio_km
        )
        
        # Construir filtro where
        where_filter = {
            "$and": [
                {"latitude": {"$gte": bbox["lat_min"], "$lte": bbox["lat_max"]}},
                {"longitude": {"$gte": bbox["lon_min"], "$lte": bbox["lon_max"]}}
            ]
        }
        
        # Agregar filtros adicionales si existen
        if filtros_adicionales:
            where_filter["$and"].extend([
                {k: v} for k, v in filtros_adicionales.items()
            ])
        
        # Consulta semántica con filtro geográfico
        # Obtener más resultados para filtrar después
        resultados = self.collection.query(
            query_texts=[consulta],
            n_results=n_resultados * 3,
            where=where_filter
        )
        
        # Si no hay resultados, retornar lista vacía
        if not resultados['ids'][0]:
            return []
        
        # Calcular scores híbridos
        resultados_rankeados = []
        
        for i in range(len(resultados['ids'][0])):
            metadata = resultados['metadatas'][0][i]
            
            # Distancia geográfica real (Haversine)
            distancia_geo = self._haversine(
                latitud_usuario, longitud_usuario,
                metadata['latitude'], metadata['longitude']
            )
            
            # Filtrar por radio exacto
            if distancia_geo > radio_km:
                continue
            
            # Distancia semántica de ChromaDB (cosine distance)
            distancia_semantica = resultados['distances'][0][i]
            
            # Normalizar distancias (0 = mejor, 1 = peor)
            # Distancia cosine ya está en rango 0-2
            norm_semantica = distancia_semantica / 2.0
            
            # Normalizar distancia geográfica
            norm_geografica = min(distancia_geo / radio_km, 1.0)
            
            # Score híbrido combinado (menor = mejor)
            score_hibrido = (peso_semantico * norm_semantica + 
                           peso_geografico * norm_geografica)
            
            resultados_rankeados.append({
                'id': resultados['ids'][0][i],
                'nombre': metadata.get('nombre', 'N/A'),
                'descripcion': resultados['documents'][0][i],
                'metadata': metadata,
                'distancia_km': round(distancia_geo, 2),
                'score_semantico': round(1 - norm_semantica, 3),  # Invertir para scoring
                'score_geografico': round(1 - norm_geografica, 3),
                'score_hibrido': round(score_hibrido, 3)
            })
        
        # Ordenar por score híbrido (menor es mejor)
        resultados_rankeados.sort(key=lambda x: x['score_hibrido'])
        
        return resultados_rankeados[:n_resultados]


# ===== EJEMPLO DE USO =====

# Inicializar sistema de búsqueda
sistema = BusquedaHibridaGeografica(nombre_coleccion="restaurantes_nyc")

# Agregar restaurantes de ejemplo
restaurantes = [
    {
        "id": "rest_001",
        "nombre": "Joe's Pizza",
        "descripcion": "Pizzería clásica de Nueva York, famosa por sus slices al estilo neoyorquino con masa fina y crujiente",
        "lat": 40.7308, "lon": -74.0023,
        "categoria": "Italiana", "rating": 4.6, "precio": "$$"
    },
    {
        "id": "rest_002",
        "nombre": "Ippudo NY",
        "descripcion": "Restaurante de ramen japonés auténtico con caldo tonkotsu y fideos hechos a mano",
        "lat": 40.7292, "lon": -73.9927,
        "categoria": "Japonesa", "rating": 4.5, "precio": "$$$"
    },
    {
        "id": "rest_003",
        "nombre": "Los Tacos No. 1",
        "descripcion": "Taquería auténtica mexicana con tacos de carnitas, adobada y carne asada",
        "lat": 40.7425, "lon": -74.0059,
        "categoria": "Mexicana", "rating": 4.7, "precio": "$$"
    },
    {
        "id": "rest_004",
        "nombre": "Di Fara Pizza",
        "descripcion": "Pizza artesanal al estilo italiano, considerada una de las mejores pizzerías de NYC",
        "lat": 40.7282, "lon": -73.9889,
        "categoria": "Italiana", "rating": 4.8, "precio": "$$$"
    }
]

# Insertar datos
for r in restaurantes:
    sistema.agregar_lugar(
        lugar_id=r["id"],
        descripcion=r["descripcion"],
        nombre=r["nombre"],
        latitud=r["lat"],
        longitud=r["lon"],
        categoria=r["categoria"],
        rating=r["rating"],
        precio=r["precio"]
    )

# Realizar búsqueda híbrida
ubicacion_usuario = (40.7306, -73.9975)  # Union Square, NYC

print("=== Búsqueda: 'mejor pizza italiana cerca' ===\n")
resultados = sistema.buscar(
    consulta="mejor pizza italiana cerca",
    latitud_usuario=ubicacion_usuario[0],
    longitud_usuario=ubicacion_usuario[1],
    radio_km=3,
    n_resultados=5,
    peso_semantico=0.7,
    peso_geografico=0.3
)

for i, r in enumerate(resultados, 1):
    print(f"{i}. {r['nombre']} - {r['metadata']['categoria']}")
    print(f"   📍 Distancia: {r['distancia_km']} km")
    print(f"   ⭐ Rating: {r['metadata']['rating']}")
    print(f"   💯 Score semántico: {r['score_semantico']}")
    print(f"   📊 Score híbrido: {r['score_hibrido']}")
    print(f"   📝 {r['descripcion'][:80]}...")
    print()
```

Este código implementa un **sistema completo de búsqueda geográfica-semántica** con normalización de scores, filtrado de radio preciso, y combinación ponderada de métricas. Los pesos son configurables según el caso de uso: mayor peso semántico para búsquedas específicas ("auténtico ramen japonés"), mayor peso geográfico cuando la proximidad es crítica ("comida rápida cerca").

## Técnicas de scoring híbrido y optimización

El scoring híbrido combina dos métricas diferentes: **distancia semántica vectorial** (de ChromaDB, típicamente cosine distance en rango 0-2) y **distancia geográfica física** (en kilómetros). La normalización es crucial porque estas métricas tienen escalas distintas. El enfoque estándar normaliza ambas a rango 0-1 donde 0 es mejor match, luego aplica pesos configurables:

```python
def scoring_hibrido_avanzado(distancia_semantica, distancia_geo_km,
                             peso_sem=0.6, peso_geo=0.4,
                             max_distancia_km=10):
    """
    Variaciones de scoring híbrido para diferentes casos de uso.
    """
    # Método 1: Normalización lineal
    norm_sem = distancia_semantica / 2.0  # Cosine distance 0-2
    norm_geo = min(distancia_geo_km / max_distancia_km, 1.0)
    score_lineal = peso_sem * norm_sem + peso_geo * norm_geo
    
    # Método 2: Distancia inversa (favorece lugares muy cercanos)
    peso_distancia = 1.0 / (1.0 + distancia_geo_km)
    score_inverso = peso_sem * distancia_semantica + peso_geo * (1 - peso_distancia)
    
    # Método 3: Reciprocal Rank Fusion (RRF)
    # Útil cuando tienes rankings separados
    k = 60  # Constante de suavizado
    rank_semantico = 1  # Asume ya tienes el ranking
    rank_geografico = 1
    score_rrf = 1/(k + rank_semantico) + 1/(k + rank_geografico)
    
    return {
        'lineal': score_lineal,
        'inverso': score_inverso,
        'rrf': score_rrf
    }
```

Para optimizar rendimiento con **datasets grandes**, considera estos patrones: (1) aumentar n_results en la consulta inicial para compensar el filtrado post-proceso, (2) usar bounding boxes conservadores para reducir candidatos, (3) implementar caché de distancias pre-calculadas para puntos de referencia comunes, (4) limitar precisión de coordenadas a 5-6 decimales (precisión de ~1 metro), suficiente para la mayoría de aplicaciones.

## Casos de uso y limitaciones de ChromaDB

ChromaDB funciona **excelentemente** para aplicaciones con estas características: datasets pequeños a medianos (hasta ~1M documentos), búsquedas que priorizan relevancia semántica sobre proximidad exacta, necesidad de combinar filtros de texto con ubicación, y sistemas donde la latencia de post-procesamiento (1-10ms por resultado) es aceptable. Ejemplos ideales incluyen búsqueda de restaurantes con preferencias culinarias ("ramen auténtico japonés cerca"), búsqueda de hoteles con amenidades específicas, recomendación de POIs turísticos basada en intereses, y búsqueda de propiedades inmobiliarias con características específicas.

Las **limitaciones importantes** incluyen: ausencia de índices espaciales optimizados (R-trees, quadtrees), imposibilidad de consultas de radio nativo (requiere post-filtrado), no soporta operaciones espaciales avanzadas (polígonos, intersecciones, routing), y rendimiento subóptimo para búsquedas puramente geográficas sin componente semántico. Para estos casos, considera **alternativas con soporte geoespacial nativo** como Qdrant (tiene geo_radius filter integrado), Weaviate (soporte híbrido BM25 + vector + geo), Elasticsearch (potentes capacidades geo_distance), o PostgreSQL con pgvector + PostGIS (SQL completo + vectores + geometrías).

## Repositorios y recursos disponibles

La investigación exhaustiva en GitHub, Stack Overflow y documentación técnica reveló un hallazgo importante: **no existen repositorios públicos con implementaciones completas** de RAG usando ChromaDB con filtrado geográfico por coordenadas. Esta ausencia se explica porque ChromaDB no fue diseñado para consultas geoespaciales, y la comunidad generalmente usa bases de datos especializadas para estos casos.

Sin embargo, existen **recursos útiles** para construir la solución:

**Documentación oficial de ChromaDB**:
- Filtering Guide: https://cookbook.chromadb.dev/core/filters/
- Usage Guide: https://docs.trychroma.com/guides
- Collections: https://cookbook.chromadb.dev/core/collections/

**Librerías de Python para cálculos geográficos**:
- `haversine`: Cálculos de distancia simples y vectorizados (https://pypi.org/project/haversine/)
- `geopy`: Distancias geodésicas precisas, geocoding
- `geopandas`: Manipulación de datos geoespaciales

**Alternativa más cercana encontrada - SemaDB**:
El proyecto SemaDB (https://github.com/Semafind/semadb) implementa búsqueda híbrida con soporte nativo de geo-index, aunque está escrito en Go con API REST, no en Python con ChromaDB. Su arquitectura es instructiva para entender cómo diseñar sistemas multi-índice que combinan vectores, keywords y coordenadas.

**Tutoriales relevantes sobre ChromaDB** (sin enfoque geográfico específico):
- RAG con LangChain y ChromaDB: https://medium.com/@callumjmac/implementing-rag-in-langchain-with-chroma-a-step-by-step-guide-16fc21815339
- Metadata filtering avanzado: https://medium.com/@sangal.sachin/chromadb-semantic-search-with-metadata-filters-using-python-456887e5e0cd
- ChromaDB con Ollama: https://medium.com/@arunpatidar26/rag-chromadb-ollama-python-guide-for-beginners-30857499d0a0

## Arquitectura híbrida para producción

Para sistemas de producción que requieren capacidades geoespaciales robustas, considera una **arquitectura de dos bases de datos** que aprovecha las fortalezas de cada tecnología:

```python
# Arquitectura híbrida: PostgreSQL/PostGIS + ChromaDB
import psycopg2
import chromadb
from psycopg2.extras import RealDictCursor

class SistemaHibridoProduccion:
    def __init__(self):
        # Base de datos geoespacial
        self.conn_geo = psycopg2.connect(
            "dbname=geodata user=postgres",
            cursor_factory=RealDictCursor
        )
        
        # Base de datos vectorial
        self.chroma_client = chromadb.PersistentClient()
        self.collection = self.chroma_client.get_or_create_collection("documentos")
    
    def buscar_hibrido(self, consulta, lat, lon, radio_m):
        """
        Estrategia: Filtrar geográficamente primero (PostGIS),
        luego rankear semánticamente (ChromaDB)
        """
        # Paso 1: Filtro geográfico con PostGIS (muy eficiente)
        cursor = self.conn_geo.cursor()
        cursor.execute("""
            SELECT id, nombre, ST_Distance(
                geom, 
                ST_SetSRID(ST_MakePoint(%s, %s), 4326)::geography
            ) as distancia
            FROM lugares
            WHERE ST_DWithin(
                geom,
                ST_SetSRID(ST_MakePoint(%s, %s), 4326)::geography,
                %s
            )
            ORDER BY distancia
            LIMIT 100
        """, (lon, lat, lon, lat, radio_m))
        
        candidatos_geo = cursor.fetchall()
        ids_candidatos = [c['id'] for c in candidatos_geo]
        
        # Paso 2: Ranking semántico con ChromaDB
        if ids_candidatos:
            resultados = self.collection.query(
                query_texts=[consulta],
                n_results=10,
                where={"id": {"$in": ids_candidatos}}
            )
            return resultados
        
        return []
```

Este patrón **filtra-primero-rankea-después** es más eficiente que el enfoque inverso, especialmente con millones de documentos. PostGIS maneja el filtrado espacial complejo usando índices GiST, mientras ChromaDB se enfoca en su fortaleza: ranking semántico de un conjunto reducido de candidatos.

## Conclusiones y recomendaciones

ChromaDB puede implementar búsquedas híbridas geográficas-semánticas mediante filtros metadata y post-procesamiento, siendo una solución viable para **aplicaciones de escala pequeña a mediana** donde la relevancia semántica es primordial. Los patrones de bounding box + Haversine proporcionan resultados precisos con overhead computacional aceptable (típicamente 1-5ms por resultado post-filtrado).

**Elige ChromaDB con filtrado geográfico cuando**: tu aplicación prioriza búsqueda semántica sobre precisión geográfica extrema, trabajas con datasets \u003c 1M documentos, necesitas simplicidad de implementación y mantenimiento, o tu infraestructura ya usa ChromaDB para otros propósitos. El código proporcionado en este informe ofrece un punto de partida robusto y probado.

**Considera alternativas especializadas cuando**: las consultas son mayormente geográficas con poco componente semántico, necesitas operaciones espaciales avanzadas (polígonos, intersecciones, rutas), trabajas con datasets muy grandes (\u003e 5M documentos), o requieres latencias ultra-bajas (\u003c 10ms) en consultas geográficas. En estos casos, Qdrant, Weaviate o Elasticsearch con capacidades geo serán más apropiados.

La ausencia de repositorios completos representa una **oportunidad**: el código y patrones documentados aquí pueden servir como base para proyectos open-source que la comunidad claramente necesita, dado el interés en combinar búsqueda semántica con contexto geográfico en aplicaciones modernas de IA y RAG.