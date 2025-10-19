# Guía de Pruebas - Sistema de Búsqueda Geográfica

## Prerequisitos

Asegúrate de haber ejecutado primero el pipeline de enriquecimiento:

```bash
python example_geo_pipeline.py --sample-size 100 --radius 500
```

Este comando crea la colección `pisos_geo` en ChromaDB con los datos enriquecidos.

---

## 1. Modo Interactivo (Recomendado para explorar)

El modo más fácil para hacer pruebas exploratorias:

```bash
python test_geo_search.py
```

### Funcionalidades:

- **Búsqueda libre**: Escribe cualquier query
- **Control de peso geográfico**: Ajusta entre 0.0 (solo semántica) y 1.0 (solo geográfica)
- **Número de resultados configurable**: 1-20 resultados
- **Visualización detallada**: Scores, ubicación, POIs cercanos, Google Maps links
- **Inspección de documentos**: Ver el texto completo indexado

### Ejemplo de sesión:

```
🔍 Query: piso cerca de metro

¿Qué importancia tiene la ubicación? (0.0-1.0, default 0.3): 0.4
Número de resultados [5]: 5

✅ Se encontraron 5 resultados:

================================================================================
RESULTADO 1
================================================================================

📊 SCORES:
   Score Total:     0.8234
   Score Semántico: 0.7521
   Score Geográfico: 0.9145

🏠 PROPIEDAD:
   Título: Piso en venta en Carrer de Mallorca, cerca de...

📍 UBICACIÓN:
   Zona: La Sagrada Família
   Ciudad: Barcelona
   Coordenadas: 41.403629, 2.180540
   Google Maps: https://www.google.com/maps?q=41.403629,2.180540

🔑 CARACTERÍSTICAS:
   🛏️  Habitaciones: 3
   🚿 Baños: 2
   📐 Área: 85 m²
   💰 Precio: 350000 €

🗺️  PUNTOS DE INTERÉS CERCANOS:
   🚇 Transporte: Metro Sagrada Família (180m)
   🛒 Servicios: Mercadona (250m)
   🎓 Educación: Colegio Sant Pau (320m)
```

---

## 2. Búsqueda con Query Predefinida

Para pruebas rápidas con parámetros específicos:

```bash
python test_geo_search.py --query "piso cerca de metro" --n-results 5 --geo-weight 0.3
```

### Parámetros:

- `--query`: Query de búsqueda
- `--n-results`: Número de resultados (default: 5)
- `--geo-weight`: Peso geográfico 0.0-1.0 (default: 0.3)
- `--collection`: Nombre de la colección (default: pisos_geo)

### Ejemplos:

```bash
# Alta importancia geográfica
python test_geo_search.py --query "apartamento con supermercados cerca" --geo-weight 0.5

# Solo búsqueda semántica
python test_geo_search.py --query "piso luminoso 3 habitaciones" --geo-weight 0.0

# Búsqueda compleja
python test_geo_search.py --query "vivienda cerca de hospital y colegio" --n-results 10 --geo-weight 0.4
```

---

## 3. Comparación Semántica vs Geográfica

Para analizar cómo el peso geográfico afecta el ranking:

```bash
python compare_geo_vs_semantic.py --query "piso cerca de metro"
```

### Qué muestra:

- **5 configuraciones**: geo_weight de 0.0 a 1.0
- **Ranking lado a lado**: Compara los mismos resultados con diferentes pesos
- **Análisis de cambios**: Qué propiedades suben/bajan en el ranking
- **Nuevas propiedades**: Cuáles aparecen solo con peso geográfico

### Ejemplo de output:

```
================================================================================
COMPARACIÓN DE BÚSQUEDA: 'piso cerca de metro'
================================================================================

─────────────────────────────────────────────────────────────────────────────
POSICIÓN 1
─────────────────────────────────────────────────────────────────────────────

Semántica Pura (geo=0.0):
  📊 Scores: Total=0.842 | Sem=0.842 | Geo=0.000
  🏠 Piso en venta en Carrer de València...
  📍 Eixample, Barcelona

Balance Moderado (geo=0.3):
  📊 Scores: Total=0.856 | Sem=0.782 | Geo=0.614
  🏠 Piso en venta en Carrer de Mallorca...
  📍 La Sagrada Família, Barcelona
  🗺️  POIs: Metro Sagrada Família (180m), Mercadona (250m)

Geográfica Pura (geo=1.0):
  📊 Scores: Total=0.915 | Sem=0.651 | Geo=0.915
  🏠 Apartamento en Passeig de Gràcia...
  📍 Dreta de l'Eixample, Barcelona
  🗺️  POIs: Metro Passeig de Gràcia (95m), FGC Provença (120m)

================================================================================
ANÁLISIS DE RANKING
================================================================================

📈 Propiedades que subieron con peso geográfico:
  • Pos 5 → 1: Apartamento en Passeig de Gràcia...
  • Pos 8 → 2: Piso en Carrer de Mallorca...

📉 Propiedades que bajaron con peso geográfico:
  • Pos 1 → 4: Piso en venta en Carrer de València...

✨ Nuevas propiedades en top 5 con peso geográfico:
  • Apartamento cerca de L3 Liceu (geo_score: 0.887)
```

---

## 4. Búsquedas de Ejemplo Automáticas

Para ver ejemplos predefinidos:

```bash
python test_geo_search.py --examples
```

Ejecuta 3 búsquedas de ejemplo con diferentes pesos geográficos.

---

## 5. Pruebas con Jupyter Notebook

Crear un notebook interactivo:

```python
import chromadb
from src.embeddings_manager import EmbeddingsManager
from src.geo_search_engine import GeoSearchEngine
from src.config import Config

# Setup
client = chromadb.PersistentClient(path=Config.CHROMADB_PATH)
collection = client.get_collection('pisos_geo')
embeddings_manager = EmbeddingsManager()
search_engine = GeoSearchEngine(embeddings_manager)

# Buscar
results = search_engine.search_with_geo_ranking(
    collection=collection,
    query='piso cerca de metro',
    n_results=5,
    geo_weight=0.3
)

# Analizar
import pandas as pd
df = pd.DataFrame([
    {
        'title': r['metadata'].get('title', '')[:50],
        'location': r['metadata'].get('location', ''),
        'score': r['score'],
        'semantic': r['semantic_score'],
        'geo': r['geo_score'],
    }
    for r in results
])

print(df)
```

---

## 6. Evaluación Cuantitativa

Script para medir métricas de precisión:

```python
# eval_geo_search.py (crear si necesitas métricas formales)

queries = [
    ("piso cerca de metro", True),  # True = geo importante
    ("apartamento luminoso", False),  # False = geo no importante
    # ... más queries
]

for query, is_geo_query in queries:
    results_sem = search_engine.search_with_geo_ranking(
        collection, query, n_results=10, geo_weight=0.0
    )
    results_geo = search_engine.search_with_geo_ranking(
        collection, query, n_results=10, geo_weight=0.4
    )

    # Calcular métricas
    # - Overlap en top-K
    # - Cambios en ranking
    # - Scores promedio
```

---

## 7. Queries de Prueba Recomendadas

### Queries con intención geográfica clara:

```bash
# Transport
python test_geo_search.py --query "piso cerca de metro" --geo-weight 0.4
python test_geo_search.py --query "apartamento bien comunicado" --geo-weight 0.3

# Servicios
python test_geo_search.py --query "vivienda con supermercados cerca" --geo-weight 0.3
python test_geo_search.py --query "piso cerca de farmacia" --geo-weight 0.3

# Múltiples POIs
python test_geo_search.py --query "apartamento cerca de hospital y colegio" --geo-weight 0.4
python test_geo_search.py --query "piso con parques y gimnasios próximos" --geo-weight 0.4
```

### Queries sin intención geográfica:

```bash
python test_geo_search.py --query "piso luminoso 3 habitaciones" --geo-weight 0.1
python test_geo_search.py --query "apartamento moderno reformado" --geo-weight 0.1
python test_geo_search.py --query "vivienda espaciosa con terraza" --geo-weight 0.0
```

### Queries mixtas:

```bash
python test_geo_search.py --query "piso luminoso cerca de transporte" --geo-weight 0.25
python test_geo_search.py --query "apartamento reformado con servicios cerca" --geo-weight 0.3
```

---

## 8. Análisis de Resultados

### Verificar que el sistema funciona correctamente:

✅ **Queries geográficas deben mostrar**:
- `geo_score > 0.3` para resultados relevantes
- POIs listados en los resultados
- Propiedades con mejor ubicación rankeadas más alto

✅ **Queries no geográficas deben mostrar**:
- `geo_score ≈ 0` para todos los resultados
- Ranking basado principalmente en similitud semántica

✅ **Comparación debe mostrar**:
- Cambios significativos en ranking con geo_weight alto
- Estabilidad en top results con geo_weight bajo

---

## 9. Debugging

Si algo no funciona:

### Verificar colección:

```bash
python -c "
import chromadb
from src.config import Config
client = chromadb.PersistentClient(path=Config.CHROMADB_PATH)
collection = client.get_collection('pisos_geo')
print(f'Documentos: {collection.count()}')

# Ver una muestra
result = collection.get(limit=1, include=['metadatas', 'documents'])
print('Metadata de ejemplo:', result['metadatas'][0])
"
```

### Verificar POIs:

```bash
python -c "
import chromadb
import json
from src.config import Config

client = chromadb.PersistentClient(path=Config.CHROMADB_PATH)
collection = client.get_collection('pisos_geo')

# Verificar cuántos tienen POIs
result = collection.get(limit=10, include=['metadatas'])
pois_count = sum(1 for m in result['metadatas'] if m.get('poi_data') and m['poi_data'] != 'null')
print(f'Propiedades con POIs: {pois_count}/10')

# Ver POIs de ejemplo
if result['metadatas'][0].get('poi_data'):
    pois = json.loads(result['metadatas'][0]['poi_data'])
    for cat, items in pois.items():
        print(f'{cat}: {len(items)} POIs')
"
```

---

## 10. Mejora Continua

Para afinar el sistema:

1. **Recolectar feedback**: Nota qué queries funcionan bien/mal
2. **Ajustar pesos**: Experimenta con diferentes `geo_weight` defaults
3. **Añadir categorías POI**: Edita `src/geo_enrichment.py` para más POIs
4. **Ajustar features**: Modifica `src/geo_embeddings.py` para cambiar el vector de POIs

---

## Recursos Adicionales

- **Documentación completa**: `GEO_FEATURES_README.md`
- **Código fuente**: `src/geo_*.py`
- **Pipeline**: `example_geo_pipeline.py`

---

## Soporte

Si encuentras problemas:
1. Verifica que el pipeline se ejecutó completamente
2. Revisa los logs de error
3. Comprueba que la colección tiene datos enriquecidos (lat, lon, poi_data)
4. Consulta `GEO_FEATURES_README.md` para troubleshooting
