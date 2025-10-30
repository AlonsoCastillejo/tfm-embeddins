"""
Script para borrar la base de datos ChromaDB y empezar limpio
"""

import chromadb
import shutil
import os
import sys
from pathlib import Path

# Añadir directorio raíz al path para imports
ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.core.config import Config

def reset_database():
    """Borra completamente la base de datos ChromaDB"""

    print("🗑️  Eliminando base de datos ChromaDB...")

    try:
        # Método 1: Intentar borrar la colección
        client = chromadb.PersistentClient(path=Config.CHROMADB_PATH)
        client.delete_collection(Config.COLLECTION_NAME_GEO)
        print(f"✓ Colección '{Config.COLLECTION_NAME_GEO}' eliminada")
    except Exception as e:
        print(f"- No se pudo eliminar colección: {e}")

    # Método 2: Borrar directorio completo (más seguro)
    if os.path.exists(Config.CHROMADB_PATH):
        shutil.rmtree(Config.CHROMADB_PATH)
        print(f"✓ Directorio '{Config.CHROMADB_PATH}' eliminado")
    else:
        print("- No había directorio ChromaDB")

    print("🆕 Base de datos lista para cargar datos nuevos")

if __name__ == "__main__":
    reset_database()