from pathlib import Path
from sentence_transformers import SentenceTransformer


class ESM2Embedder:
    """Генератор эмбеддингов через SentenceTransformer, идентичный пайплайну индексации базы."""

    def __init__(self, model_path: str = "./models/esm2_8M"):
        path = Path(model_path)
        # Если локальная папка существует — грузим с диска, иначе как имя модели HuggingFace
        target = str(path.resolve()) if path.exists() else model_path
        self.model = SentenceTransformer(target)

    def embed(self, sequence: str) -> list[float]:
        """Кодирует одну последовательность CDR3 в вектор размерностью 320."""
        clean_seq = sequence.strip().upper()
        embedding = self.model.encode(clean_seq, convert_to_numpy=True)
        return embedding.tolist()

    def embed_batch(self, sequences: list[str]) -> list[list[float]]:
        """Пакетное кодирование списка последовательностей."""
        clean_seqs = [s.strip().upper() for s in sequences]
        embeddings = self.model.encode(clean_seqs, convert_to_numpy=True)
        return embeddings.tolist()
