"""
Normalización de nombres de ciudades para manejar variantes lingüísticas.
Resuelve el problema de Valencia/València y similares.
"""

# Mapeo de variantes de nombres de ciudades
CITY_VARIANTS = {
    # Valencia/València
    'Valencia': ['Valencia', 'València'],
    'València': ['Valencia', 'València'],

    # Otras variantes potenciales
    'Sevilla': ['Sevilla', 'Seville'],
    'Zaragoza': ['Zaragoza', 'Saragossa'],
    'Barcelona': ['Barcelona'],
    'Madrid': ['Madrid'],
    'Málaga': ['Málaga', 'Malaga'],
    'Bilbao': ['Bilbao', 'Bilbo'],
    'San Sebastián': ['San Sebastián', 'Donostia', 'San Sebastian', 'Donostia-San Sebastián'],
    'Alicante': ['Alicante', 'Alacant'],
    'Castellón': ['Castellón', 'Castelló', 'Castellon', 'Castello'],
    'La Coruña': ['La Coruña', 'A Coruña', 'La Coruna', 'A Coruna'],
    'Gerona': ['Gerona', 'Girona'],
    'Lérida': ['Lérida', 'Lleida', 'Lerida'],
    'Orense': ['Orense', 'Ourense'],
}


def get_city_variants(city: str) -> list:
    """
    Obtiene todas las variantes aceptables de un nombre de ciudad.

    Args:
        city: Nombre de la ciudad

    Returns:
        Lista de variantes (incluye la original si no hay mapeo)
    """
    # Normalizar espacios y capitalización básica
    city_clean = city.strip()

    # Buscar en el mapeo
    variants = CITY_VARIANTS.get(city_clean, [city_clean])

    return variants


def cities_match(city1: str, city2: str) -> bool:
    """
    Verifica si dos nombres de ciudad son equivalentes.

    Args:
        city1: Primera ciudad
        city2: Segunda ciudad

    Returns:
        True si son la misma ciudad (considerando variantes)
    """
    if not city1 or not city2:
        return False

    variants1 = get_city_variants(city1)
    variants2 = get_city_variants(city2)

    # Verificar si hay intersección
    return bool(set(variants1) & set(variants2))


def normalize_city_name(city: str) -> str:
    """
    Normaliza un nombre de ciudad a su forma canónica (primera del mapeo).

    Args:
        city: Nombre de la ciudad

    Returns:
        Nombre normalizado
    """
    if not city:
        return city

    city_clean = city.strip()

    # Buscar la variante canónica (primera en la lista)
    for canonical, variants in CITY_VARIANTS.items():
        if city_clean in variants:
            return canonical

    # Si no hay mapeo, devolver la original
    return city_clean


# Ejemplos de uso:
if __name__ == "__main__":
    print("Pruebas de normalización de ciudades:")
    print()

    # Test 1: Valencia/València
    print("Test 1: Valencia/València")
    print(f"  cities_match('Valencia', 'València'): {cities_match('Valencia', 'València')}")
    print(f"  get_city_variants('Valencia'): {get_city_variants('Valencia')}")
    print(f"  normalize_city_name('València'): {normalize_city_name('València')}")
    print()

    # Test 2: San Sebastián/Donostia
    print("Test 2: San Sebastián/Donostia")
    print(f"  cities_match('San Sebastián', 'Donostia'): {cities_match('San Sebastián', 'Donostia')}")
    print(f"  get_city_variants('Donostia'): {get_city_variants('Donostia')}")
    print()

    # Test 3: Ciudad sin variantes
    print("Test 3: Madrid (sin variantes)")
    print(f"  cities_match('Madrid', 'Madrid'): {cities_match('Madrid', 'Madrid')}")
    print(f"  get_city_variants('Madrid'): {get_city_variants('Madrid')}")
    print()

    # Test 4: Ciudad no mapeada
    print("Test 4: Granada (no mapeada)")
    print(f"  cities_match('Granada', 'Granada'): {cities_match('Granada', 'Granada')}")
    print(f"  get_city_variants('Granada'): {get_city_variants('Granada')}")
