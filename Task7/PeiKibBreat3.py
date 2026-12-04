
#
import os
from typing import TypedDict, List, Dict, Any
import torch
from transformers import AutoTokenizer, AutoModel

import chromadb
from chromadb import Documents, EmbeddingFunction, Embeddings
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI
from sentence_transformers import SentenceTransformer



model = SentenceTransformer('../models/esm2_8M')
collection = chromadb.PersistentClient(path="../antibody_chroma_db").get_or_create_collection(
    name="antibody_protein_sequences",
    metadata={"hnsw:space": "cosine"},
)

llm = ChatOpenAI(
    base_url="http://localhost:8080/v1",
    api_key="not-needed",
    model="maple",
    temperature=0.5,)

# 2. Состояние графа (адаптировано под антитела)
class AntibodySearchState(TypedDict):
    query_sequence: str
    retrieved_hits: List[Dict[str, Any]]
    analysis_report: str


# 3. Узлы графа
def search_antibodies_node(state: AntibodySearchState) -> Dict[str, Any]:
    """Кодирует последовательность через SentenceTransformer и ищет по векторам."""
    seq = state["query_sequence"].strip().upper()

    # Получаем эмбеддинг через вашу модель и конвертируем numpy-массив в list
    query_vector = model.encode(seq, normalize_embeddings=True).tolist()

    results = collection.query(
        query_embeddings=[query_vector],  # Передаем вектор напрямую, а не текст
        n_results=3,
        where=state.get("metadata_filter"),
        include=["documents", "metadatas", "distances"]
    )
    # print(results)

    hits = []
    # Проверяем, что база вернула результаты
    if results["ids"] and results["ids"][0]:
        for i in range(len(results["ids"][0])):
            similarity = 1 - results["distances"][0][i]
            hits.append({
                "id": results["ids"][0][i],
                "similarity_score": round(similarity, 4),
                "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                "sequence": results["documents"][0][i] if results["documents"] else ""
            })

    return {"retrieved_hits": hits}


def analyze_antibodies_node(state: AntibodySearchState) -> Dict[str, Any]:
    """Анализ найденных гомологов антител с помощью LLM."""
    hits = state["retrieved_hits"]
    if not hits:
        return {"analysis_report": "Близких последовательностей антител в базе не найдено."}

    prompt = (
        f"Ты эксперт по биоинформатике антител. Целевая последовательность: {state['query_sequence']}\n"
        f"Топ совпадений из векторной базы:\n{hits}\n\n"
        "Проанализируй найденные последовательности: оцени степень гомологии "
        "и сделай вывод на основе метаданных."
    )
    response = llm.invoke(prompt)
    return {"analysis_report": response.content}


# 4. Сборка графа
builder = StateGraph(AntibodySearchState)
builder.add_node("vector_search", search_antibodies_node)
builder.add_node("bio_analysis", analyze_antibodies_node)

builder.add_edge(START, "vector_search")
builder.add_edge("vector_search", "bio_analysis")
builder.add_edge("bio_analysis", END)

antibody_agent = builder.compile()


# 5. Пример запуска
if __name__ == "__main__":
    print("> Биоинформатический RAG-инструмент для поиска последовательностей антител в кастомной базе данных\n")
    print("> Для получения данных о совпадениях введите интересуемую последовательность после знака >\n")
    print("> Для выхода введите 'пока' 'выход', 'exit' или 'q'\n")
    #
    while True:
        user_message = input("> ").strip()
        #
        if user_message.lower() in ['пока', 'выход', 'exit', 'q']:
            print("PKB: Пока!")
            break
        #
        initial_state = {
            "query_sequence": user_message,
            "metadata_filter": None,  # Можно передать фильтр, если в базе есть метаданные
            "retrieved_hits": [],
            "analysis_report": ""
        }

        result = antibody_agent.invoke(initial_state)

        print("=== РЕЗУЛЬТАТЫ ПОИСКА ===")
        for h in result["retrieved_hits"]:
            print(f"ID: {h['id']} | Score: {h['similarity_score']} | Meta: {h['metadata']}")

        print("\n=== АНАЛИЗ LLM ===")
        print(result["analysis_report"])
        print("\n=== ===== ===")
