from pathlib import Path
from typing import Any
import chromadb
from chromadb.config import Settings


class AntibodyChromaClient:
    """Клиент для поиска похожих последовательностей CDR3 антител в ChromaDB."""

    def __init__(
        self,
        persist_dir: str = "./data/antibody_chroma_db",
        collection_name: str = "antibody_protein_sequences",
        expected_dim: int = 320
    ):
        self.expected_dim = expected_dim
        db_path = Path(persist_dir)
        if not db_path.exists():
            raise FileNotFoundError(
                f"Директория ChromaDB не найдена: {db_path.resolve()}."
            )

        self.client = chromadb.PersistentClient(
            path=str(db_path),
            settings=Settings(anonymized_telemetry=False)
        )

        try:
            self.collection = self.client.get_collection(name=collection_name)
        except Exception as e:
            available = [c.name for c in self.client.list_collections()]
            raise ValueError(
                f"Коллекция '{collection_name}' не найдена в {db_path}. "
                f"Доступные коллекции: {available}"
            ) from e

    def search_by_embedding(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        dataset_filter: str | None = None,
        group_filter: str | None = None
    ) -> list[dict[str, Any]]:
        """Ищет похожие CDR3 последовательности с опциональной фильтрацией по dataset и group."""
        if len(query_embedding) != self.expected_dim:
            raise ValueError(
                f"Ожидался вектор размерностью {self.expected_dim}, "
                f"получено: {len(query_embedding)}."
            )

        # Формирование фильтра метаданных ChromaDB
        conditions = []
        if dataset_filter:
            conditions.append({"dataset": dataset_filter})
        if group_filter:
            conditions.append({"group": group_filter})

        where_filter: dict[str, Any] | None = None
        if len(conditions) == 1:
            where_filter = conditions[0]
        elif len(conditions) > 1:
            where_filter = {"$and": conditions}

        query_kwargs: dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": top_k,
            "include": ["metadatas", "documents", "distances"]
        }
        if where_filter:
            query_kwargs["where"] = where_filter

        results = self.collection.query(**query_kwargs)

        if not results["ids"] or not results["ids"][0]:
            return []

        hits: list[dict[str, Any]] = []
        for seq_id, dist, meta, doc in zip(
            results["ids"][0],
            results["distances"][0],
            results["metadatas"][0],
            results["documents"][0]
        ):
            meta = meta or {}
            cosine_dist = float(dist)
            hits.append({
                "id": seq_id,
                "cdr3_sequence": doc or "",
                "dataset": meta.get("dataset"),
                "group": meta.get("group"),
                "cosine_distance": round(cosine_dist, 6),
                "cosine_similarity": round(1.0 - cosine_dist, 6)
            })

        return hits

    def count(self) -> int:
        """Возвращает количество последовательностей антител в коллекции."""
        return self.collection.count()
