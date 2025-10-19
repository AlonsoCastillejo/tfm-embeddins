import pandas as pd
from .embeddings_manager import EmbeddingsManager
from .database_manager import DatabaseManager
from .query_enhancer import QueryEnhancer
from .config import Config

class PropertySearchEngine:
    
    def __init__(self):
        self.embeddings_manager = EmbeddingsManager()
        self.db_manager = DatabaseManager()
        self.collection = self.db_manager.get_or_create_collection()
        self.query_enhancer = QueryEnhancer()

        # Mapeo de terminos para fallback (si LLM falla)
        self.query_mapping = {
            'chip': 'cheap inexpensive low-cost affordable budget',
            'cheap': 'inexpensive affordable budget low-cost',
            'expensive': 'costly high-end luxury premium pricey',
            'big': 'large spacious roomy vast huge',
            'small': 'compact tiny little cozy',
            'flat': 'apartment unit condo',
            'house': 'home dwelling residence property',
            'near': 'close proximity nearby',
            'center': 'central downtown city-center',
            'modern': 'contemporary new renovated updated'
        }

    # Mejorar consulta con terminos similares
    def enhance_query(self, query):
        enhanced = query.lower()
        
        for term, expansion in self.query_mapping.items():
            if term in enhanced:
                enhanced = enhanced.replace(term, f"{term} {expansion}")
        
        return enhanced
    
    # Calcular puntuación mejorada con metadata estructurada
    def calculate_relevance_score(self, doc, meta, distance, query):
        # Score semántico base
        semantic_score = max(0, 1 - distance)

        # Score de completitud de datos (ya calculado en metadata)
        completeness_score = meta.get('completeness_score', 0.5)

        # Bonificaciones por datos críticos
        critical_bonus = 0
        if meta.get('precio') and meta['precio'] > 0:
            critical_bonus += 0.15
        if meta.get('Habitaciones') and meta['Habitaciones'] > 0:
            critical_bonus += 0.10
        if meta.get('metros') and meta['metros'] > 0:
            critical_bonus += 0.10

        # Bonus por ubicación específica
        location_bonus = 0
        if meta.get('barrio') and meta['barrio'] != 'No especificado':
            location_bonus += 0.05
        if meta.get('distrito') and meta['distrito'] != 'No especificado':
            location_bonus += 0.05

        # Score final ponderado
        final_score = (
            semantic_score * 0.6 +          # Relevancia semántica (texto)
            completeness_score * 0.2 +      # Completitud de datos
            critical_bonus +                # Datos críticos presentes
            location_bonus                  # Información de ubicación
        )

        return min(1.0, max(0, final_score))  # Normalizar entre 0-1

    # ============================================================================
    # NUEVO: CONSTRUCCIÓN DE FILTROS NATIVOS DE CHROMADB
    # ============================================================================
    def _build_where_clause(self, filters):
        """
        Construye cláusula WHERE para filtros nativos de ChromaDB.

        ChromaDB soporta operadores: $eq, $ne, $gt, $gte, $lt, $lte, $in, $nin
        Y operadores lógicos: $and, $or

        Docs: https://docs.trychroma.com/usage-guide#filtering-by-metadata
        """
        where_conditions = []

        # Filtro de habitaciones (exacto)
        if filters.get('habitaciones'):
            where_conditions.append({
                "Habitaciones": {"$eq": float(filters['habitaciones'])}
            })

        # Filtro de metros mínimos
        if filters.get('metros_min'):
            where_conditions.append({
                "metros": {"$gte": float(filters['metros_min'])}
            })

        # Filtro de metros máximos
        if filters.get('metros_max'):
            where_conditions.append({
                "metros": {"$lte": float(filters['metros_max'])}
            })

        # Filtro de precio mínimo
        if filters.get('precio_min'):
            where_conditions.append({
                "precio": {"$gte": float(filters['precio_min'])}
            })

        # Filtro de precio máximo
        if filters.get('precio_max'):
            where_conditions.append({
                "precio": {"$lte": float(filters['precio_max'])}
            })

        # Filtro de localidad (ciudad) - IMPORTANTE para búsquedas por ubicación
        if filters.get('localidad'):
            where_conditions.append({
                "localidad": {"$eq": filters['localidad']}
            })

        # Filtro de tipo de propiedad
        if filters.get('tipo'):
            where_conditions.append({
                "tipo": {"$eq": filters['tipo']}
            })

        # Filtro de barrio
        if filters.get('barrio'):
            where_conditions.append({
                "barrio": {"$eq": filters['barrio']}
            })

        # Filtro de distrito
        if filters.get('distrito'):
            where_conditions.append({
                "distrito": {"$eq": filters['distrito']}
            })

        # Si hay múltiples condiciones, usar $and
        if len(where_conditions) == 0:
            return None
        elif len(where_conditions) == 1:
            return where_conditions[0]
        else:
            return {"$and": where_conditions}

    # ============================================================================
    # NUEVO: BÚSQUEDA CON EMBEDDINGS HÍBRIDOS (SEMÁNTICO + NUMÉRICO)
    # ============================================================================
    def search(self, query, n_results=None):
        """
        Búsqueda usando embeddings HÍBRIDOS que combinan:
        - Similitud semántica del texto (3072 dims)
        - Similitud numérica de metadatos (5 dims: precio, metros, hab, baños, precio/m²)

        La búsqueda vectorial considera AUTOMÁTICAMENTE ambos aspectos al calcular distancias.
        """

        if n_results is None:
            n_results = Config.DEFAULT_RESULTS

        # 1. Analizar consulta con LLM para extraer intención y filtros
        query_info = self.query_enhancer.get_enhanced_query_info(query)
        semantic_query = query_info['semantic_query']
        filters = query_info['filters']

        # 2. Generar embedding HÍBRIDO de la query
        # Incluye features numéricas extraídas de los filtros (si existen)
        query_metadata = {
            'precio': filters.get('precio_max', 0) or filters.get('precio_min', 0),
            'metros': filters.get('metros_max', 0) or filters.get('metros_min', 0),
            'Habitaciones': filters.get('habitaciones', 0),
            'Baños': 0,  # No suele estar en queries
            'precio_por_m2': 0  # Se calcula automáticamente
        }

        # Calcular precio_por_m2 si tenemos ambos datos
        if query_metadata['precio'] > 0 and query_metadata['metros'] > 0:
            query_metadata['precio_por_m2'] = query_metadata['precio'] / query_metadata['metros']

        # Generar embedding híbrido (semántico + numérico)
        query_embedding = self.embeddings_manager.generate_hybrid_embedding(
            semantic_query,
            query_metadata,
            use_large_model=True
        )

        # 3. Construir cláusula WHERE para filtros nativos de ChromaDB
        where_clause = self._build_where_clause(filters)

        # 4. Buscar en ChromaDB con FILTROS NATIVOS + similitud vectorial híbrida
        # ChromaDB filtra PRIMERO por metadata, LUEGO calcula similitud vectorial
        search_params = {
            "query_embeddings": [query_embedding],
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"]
        }

        # Solo añadir where si hay filtros
        if where_clause:
            search_params["where"] = where_clause
            print(f"🔍 Aplicando filtros: {where_clause}")

        try:
            results = self.collection.query(**search_params)
        except Exception as e:
            print(f"⚠️  Error con filtros estrictos: {e}")
            print("   Reintentando sin filtros...")
            # Fallback: buscar sin filtros si hay error
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results,
                include=["documents", "metadatas", "distances"]
            )

        if not results['documents'][0]:
            return []

        # 4. Procesar resultados y calcular relevancia final
        final_results = []
        for doc, meta, distance in zip(results['documents'][0], results['metadatas'][0], results['distances'][0]):
            score = self.calculate_relevance_score(doc, meta, distance, query)
            final_results.append({
                'document': doc,
                'metadata': meta,
                'distance': distance,
                'relevance_score': score
            })

        # 5. Ordenar por relevancia
        final_results.sort(key=lambda x: x['relevance_score'], reverse=True)

        # 6. Eliminar duplicados por URL
        unique_results = []
        seen_urls = set()

        for result in final_results:
            url = result['metadata'].get('url', '')
            if url not in seen_urls:
                seen_urls.add(url)
                unique_results.append(result)

        return unique_results

    # ============================================================================
    # CÓDIGO ANTERIOR: BÚSQUEDA CON FILTROS POSTERIORES (COMENTADO PARA REFERENCIA)
    # ============================================================================
    # def search_with_post_filters(self, query, n_results=None):
    #     """
    #     VERSIÓN ANTERIOR: Búsqueda semántica con filtros aplicados DESPUÉS.
    #
    #     PROBLEMA: Los filtros se aplican DESPUÉS de la búsqueda vectorial,
    #     lo que significa que podemos perder resultados relevantes que no
    #     estaban en el top-K semántico inicial.
    #     """
    #
    #     if n_results is None:
    #         n_results = Config.DEFAULT_RESULTS
    #
    #     # 1. Analizar consulta con LLM
    #     query_info = self.query_enhancer.get_enhanced_query_info(query)
    #     semantic_query = query_info['semantic_query']
    #     filters = query_info['filters']
    #
    #     # 2. Generar embedding de la query semántica mejorada
    #     query_embedding = self.embeddings_manager.generate_embedding(semantic_query, use_large_model=True)
    #
    #     # 3. Buscar en ChromaDB (más resultados para luego filtrar)
    #     search_results = min(n_results * 3, 30)
    #     results = self.collection.query(
    #         query_embeddings=[query_embedding],
    #         n_results=search_results,
    #         include=["documents", "metadatas", "distances"]
    #     )
    #
    #     if not results['documents'][0]:
    #         return []
    #
    #     # 4. Aplicar filtros estructurados
    #     filtered_results = []
    #     for doc, meta, distance in zip(results['documents'][0], results['metadatas'][0], results['distances'][0]):
    #         if self._apply_filters(meta, filters):
    #             score = self.calculate_relevance_score(doc, meta, distance, query)
    #             filtered_results.append({
    #                 'document': doc,
    #                 'metadata': meta,
    #                 'distance': distance,
    #                 'relevance_score': score
    #             })
    #
    #     # 5. Si hay pocos resultados con filtros, relajar filtros
    #     if len(filtered_results) < n_results and filters:
    #         print(f"⚠️  Solo {len(filtered_results)} resultados con filtros estrictos, relajando criterios...")
    #         # Buscar sin filtros estrictos
    #         for doc, meta, distance in zip(results['documents'][0], results['metadatas'][0], results['distances'][0]):
    #             if not any(result['metadata'].get('url') == meta.get('url') for result in filtered_results):
    #                 score = self.calculate_relevance_score(doc, meta, distance, query)
    #                 filtered_results.append({
    #                     'document': doc,
    #                     'metadata': meta,
    #                     'distance': distance,
    #                     'relevance_score': score
    #                 })
    #
    #     # 6. Ordenar por relevancia
    #     filtered_results.sort(key=lambda x: x['relevance_score'], reverse=True)
    #
    #     # 7. Eliminar duplicados por URL
    #     unique_results = []
    #     seen_urls = set()
    #
    #     for result in filtered_results:
    #         url = result['metadata'].get('url', '')
    #         if url not in seen_urls:
    #             seen_urls.add(url)
    #             unique_results.append(result)
    #
    #     return unique_results[:n_results]

    # ============================================================================
    # CÓDIGO ANTERIOR: MÉTODO DE FILTRADO POSTERIOR (COMENTADO)
    # ============================================================================
    # def _apply_filters(self, metadata, filters):
    #     """
    #     VERSIÓN ANTERIOR: Aplica filtros exactos a los metadatos DESPUÉS de la búsqueda.
    #
    #     PROBLEMA: Ya no se usa con embeddings híbridos, porque la información numérica
    #     ahora está integrada directamente en el embedding, por lo que la similitud
    #     vectorial ya considera estos factores automáticamente.
    #     """
    #     if not filters:
    #         return True
    #
    #     # Filtro de precio
    #     if 'precio_max' in filters:
    #         precio = metadata.get('precio')
    #         if precio and precio > filters['precio_max']:
    #             return False
    #
    #     if 'precio_min' in filters:
    #         precio = metadata.get('precio')
    #         if precio and precio < filters['precio_min']:
    #             return False
    #
    #     # Filtro de habitaciones
    #     if 'habitaciones' in filters:
    #         habitaciones = metadata.get('Habitaciones')
    #         if habitaciones and habitaciones != filters['habitaciones']:
    #             return False
    #
    #     # Filtro de tipo
    #     if 'tipo' in filters:
    #         tipo = metadata.get('tipo', '').lower()
    #         if filters['tipo'].lower() not in tipo:
    #             return False
    #
    #     # Filtro de localidad
    #     if 'localidad' in filters:
    #         localidad = metadata.get('localidad', '').lower()
    #         if filters['localidad'].lower() not in localidad:
    #             return False
    #
    #     # Filtro de metros
    #     if 'metros_min' in filters:
    #         metros = metadata.get('metros')
    #         if metros and metros < filters['metros_min']:
    #             return False
    #
    #     if 'metros_max' in filters:
    #         metros = metadata.get('metros')
    #         if metros and metros > filters['metros_max']:
    #             return False
    #
    #     return True

