import csv
import os
from pathlib import Path
from fastmcp import FastMCP
from Bio import SeqIO
from bio_embedder import ESM2Embedder
from chroma_client import AntibodyChromaClient

mcp = FastMCP(name="AntibodySequenceMCP")

CHROMA_PATH = os.getenv("CHROMA_DB_PATH", "./data/antibody_chroma_db")
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION", "antibody_protein_sequences")
ESM_MODEL_PATH = os.getenv("ESM2_MODEL_PATH", "./models/esm2_8M")

embedder = ESM2Embedder(model_path=ESM_MODEL_PATH)
db = AntibodyChromaClient(persist_dir=CHROMA_PATH, collection_name=COLLECTION_NAME)


@mcp.tool
def read_sequence_file(file_path: str) -> list[dict]:
    """Читает файл с последовательностями CDR3 (.fasta, .fa, .csv, .tsv) и возвращает список записей."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Файл не найден: {file_path}")

    ext = path.suffix.lower()
    if ext in {".fasta", ".fa", ".faa"}:
        return [
            {
                "id": record.id,
                "description": record.description,
                "sequence": str(record.seq)
            }
            for record in SeqIO.parse(path, "fasta")
        ]

    if ext in {".csv", ".tsv"}:
        delimiter = "\t" if ext == ".tsv" else ","
        records = []
        with path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter=delimiter)
            for idx, row in enumerate(reader):
                seq = row.get("CDR3") or row.get("cdr3") or row.get("sequence")
                if seq:
                    records.append({
                        "id": row.get("id") or f"row_{idx}",
                        "sequence": seq.strip(),
                        "dataset": row.get("Dataset") or row.get("dataset"),
                        "group": row.get("Group") or row.get("group")
                    })
        return records

    raise ValueError(f"Неподдерживаемый формат файла: {ext}. Используйте FASTA или CSV/TSV.")


@mcp.tool
def search_similar_antibodies(
    cdr3_sequence: str,
    top_k: int = 5,
    similarity_threshold: float = 0.8,
    dataset: str | None = None,
    group: str | None = None
) -> dict:
    """
    Ищет похожие последовательности CDR3 антител в ChromaDB.
    Возвращает статус MATCH_FOUND (если есть совпадения >= similarity_threshold) 
    или NO_MATCH (с перечислением групп топ-5 ближайших записей).
    """
    query_embedding = embedder.embed(cdr3_sequence)
    hits = db.search_by_embedding(
        query_embedding=query_embedding,
        top_k=top_k,
        dataset_filter=dataset,
        group_filter=group
    )

    high_sim_hits = [h for h in hits if h["cosine_similarity"] >= similarity_threshold]
    top5_groups = list({h["group"] for h in hits[:5] if h.get("group") is not None})

    if high_sim_hits:
        return {
            "status": "MATCH_FOUND",
            "query_sequence": cdr3_sequence,
            "matched_variants": high_sim_hits,
            "summary_hint": f"Найдено {len(high_sim_hits)} вариантов с cosine_similarity >= {similarity_threshold}."
        }

    return {
        "status": "NO_MATCH",
        "query_sequence": cdr3_sequence,
        "nearest_5_groups": top5_groups,
        "nearest_5_hits": hits[:5],
        "summary_hint": f"Вариантов с cosine_similarity >= {similarity_threshold} не найдено. Группы 5 ближайших: {top5_groups}"
    }
