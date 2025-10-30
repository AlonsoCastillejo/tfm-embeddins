"""
Extractor de ubicaciones usando LLM (OpenAI).
Mejora la detección de barrios/distritos específicos mediante análisis inteligente de queries.
"""

import os
import json
from typing import Optional, Tuple, Dict
from openai import OpenAI


class LLMLocationExtractor:
    """Extrae ubicaciones estructuradas de queries usando OpenAI."""

    def __init__(self):
        """Inicializa el cliente de OpenAI."""
        self.client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
        self._cache = {}  # Cache simple para evitar llamadas repetidas

    def extract_location(self, query: str) -> Optional[Dict[str, str]]:
        """
        Extrae ubicación estructurada de una query usando LLM.

        Args:
            query: Query del usuario (puede ser mejorada con sinónimos)

        Returns:
            Dict con 'city', 'district', 'full_address' o None si no detecta ubicación
            Ejemplo: {'city': 'Madrid', 'district': 'Carabanchel', 'full_address': 'Carabanchel, Madrid, España'}
        """
        # Verificar cache
        if query in self._cache:
            return self._cache[query]

        try:
            # Prompt optimizado para extracción de ubicaciones
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",  # Modelo rápido y barato
                messages=[
                    {
                        "role": "system",
                        "content": """Eres un experto en extraer ubicaciones de búsquedas inmobiliarias en España.

Tu tarea: Extraer ciudad y barrio/distrito de la query.

Formato de salida (JSON):
{
  "city": "nombre_ciudad",
  "district": "nombre_barrio_o_distrito",
  "country": "España"
}

Reglas:
1. Si NO hay ubicación específica → retorna {"city": null, "district": null, "country": null}
2. Si solo hay ciudad → {"city": "X", "district": null, "country": "España"}
3. Si hay ciudad Y barrio → {"city": "X", "district": "Y", "country": "España"}
4. Normaliza nombres: Primera letra mayúscula, sin tildes en keys
5. Barrios comunes de Madrid: Centro, Salamanca, Chamberí, Retiro, Carabanchel, Usera, Vallecas, Tetuán, etc.
6. Ciudades comunes: Madrid, Barcelona, Valencia, Sevilla, Zaragoza, etc.

Ejemplos:
"piso en madrid carabanchel" → {"city": "Madrid", "district": "Carabanchel", "country": "España"}
"apartamento en barcelona" → {"city": "Barcelona", "district": null, "country": "España"}
"piso barato 3 habitaciones" → {"city": null, "district": null, "country": null}
"vivienda cerca de sol madrid" → {"city": "Madrid", "district": "Sol", "country": "España"}
"""
                    },
                    {
                        "role": "user",
                        "content": query
                    }
                ],
                temperature=0.0,  # Determinístico
                max_tokens=100,
                response_format={"type": "json_object"}
            )

            # Parsear respuesta
            result = json.loads(response.choices[0].message.content)

            # Validar y construir resultado
            city = result.get('city')
            district = result.get('district')
            country = result.get('country', 'España')

            if not city and not district:
                self._cache[query] = None
                return None

            # Construir dirección completa
            parts = []
            if district:
                parts.append(district)
            if city:
                parts.append(city)
            if country:
                parts.append(country)

            location_data = {
                'city': city,
                'district': district,
                'country': country,
                'full_address': ', '.join(parts)
            }

            # Guardar en cache
            self._cache[query] = location_data

            return location_data

        except Exception as e:
            print(f"⚠️  Error en LLM location extraction: {e}")
            return None

    def extract_and_geocode(self, query: str, geo_enricher) -> Optional[Tuple[float, float]]:
        """
        Extrae ubicación con LLM y geocodifica.

        Args:
            query: Query del usuario
            geo_enricher: Instancia de GeoEnricher para geocoding

        Returns:
            Tupla (lat, lon) o None
        """
        # Extraer ubicación con LLM
        location = self.extract_location(query)

        if not location:
            return None

        # Geocodificar la dirección completa
        full_address = location['full_address']
        coords = geo_enricher.geocode_address(full_address)

        if coords:
            print(f"📍 Ubicación detectada (LLM): {location['district'] or location['city']} → {coords}")

        return coords


# Singleton para reutilizar instancia
_llm_extractor = None

def get_llm_extractor() -> LLMLocationExtractor:
    """Retorna instancia singleton del extractor."""
    global _llm_extractor
    if _llm_extractor is None:
        _llm_extractor = LLMLocationExtractor()
    return _llm_extractor
