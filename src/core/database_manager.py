"""
Gestión de la base de datos vectorial ChromaDB.
Maneja colecciones, inserción y consulta de embeddings.
"""

import chromadb
from tqdm import tqdm
from .config import Config


class DatabaseManager:
    """Gestor de base de datos vectorial ChromaDB."""

    def __init__(self, db_path: str = None):
        """
        Inicializa el gestor de base de datos.

        Args:
            db_path: Ruta personalizada para ChromaDB (opcional)
        """
        path = db_path or Config.CHROMADB_PATH
        self.client = chromadb.PersistentClient(path=path)
        self.collection = None

    def get_or_create_collection(self, collection_name: str = None):
        """
        Obtiene una colección existente o crea una nueva.

        Args:
            collection_name: Nombre de la colección (usa default si no se especifica)

        Returns:
            Colección de ChromaDB
        """
        name = collection_name or Config.COLLECTION_NAME

        try:
            self.collection = self.client.get_collection(name)
            print(f"✅ Colección '{name}' cargada ({self.collection.count()} documentos)")
        except Exception:
            self.collection = self.client.create_collection(name)
            print(f"✅ Colección '{name}' creada")

        return self.collection

    def add_properties_batch(self, df, texts, embeddings, metadata_list):
        """
        Añade propiedades a la base de datos en lote.

        Args:
            df: DataFrame con propiedades
            texts: Lista de textos descriptivos
            embeddings: Lista de embeddings
            metadata_list: Lista de metadatos estructurados
        """
        if not self.collection:
            self.get_or_create_collection()

        print(f"\n📝 Agregando {len(df)} propiedades a la base de datos...")

        ids = [f"property_{i}" for i in range(len(df))]

        # Añadir en batch (más eficiente)
        for i in tqdm(range(len(df)), desc="Guardando"):
            self.collection.add(
                ids=[ids[i]],
                embeddings=[embeddings[i]],
                documents=[texts[i]],
                metadatas=[metadata_list[i]]
            )

        print(f"✅ Base de datos actualizada: {len(df)} propiedades guardadas")

    def get_stats(self):
        """
        Obtiene estadísticas de la colección.

        Returns:
            Dict con total de propiedades y muestra de datos
        """
        if not self.collection:
            self.get_or_create_collection()

        data = self.collection.get()

        return {
            'total_properties': len(data['ids']),
            'sample_metadata': data['metadatas'][:3] if data['metadatas'] else []
        }

    def reset(self, collection_name: str = None):
        """
        Elimina completamente una colección.

        Args:
            collection_name: Nombre de la colección a eliminar
        """
        name = collection_name or Config.COLLECTION_NAME

        try:
            self.client.delete_collection(name)
            print(f"🗑️  Colección '{name}' eliminada")
        except Exception:
            print(f"ℹ️  Colección '{name}' no existía")

        self.collection = None

    def list_collections(self):
        """Lista todas las colecciones disponibles."""
        collections = self.client.list_collections()
        return [col.name for col in collections]
