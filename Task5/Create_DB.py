import chromadb
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd
from sentence_transformers import SentenceTransformer

# 0. Загрузка данных

data = pd.read_csv('./data/Antibody.csv')

# 1. Инициализация клиента с сохранением в папку ./my_bio_chroma_db
client = chromadb.PersistentClient(path="../antibody_chroma_db")

# 2. Создание коллекции с косинусной метрикой сходства
collection = client.get_or_create_collection(
    name="antibody_protein_sequences",
    metadata={"hnsw:space": "cosine"}
)

# 3. Подготовка данных (ID, векторы, метаданные и описания)
ids = list(map(lambda x: f'ab{x}', data.index.values))
#
model = SentenceTransformer('../models/esm2_8M')
#
embeddings = model.encode(data.CDR3.values)
#
metadatas = [{"dataset":k, "group":v} for k,v in data[['Dataset', 'Group']].values]
#
documents = data.CDR3.values.tolist()
#
# 4. Запись данных в базу (генерирует файлы индекса на диске)
collection.add(
    ids=ids,
    embeddings=embeddings,
    metadatas=metadatas,
    documents=documents
)

print(f"База создана. Записей в коллекции: {collection.count()}")
