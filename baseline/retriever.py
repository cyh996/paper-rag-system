from config import Queryconfig
from sentence_transformers import SentenceTransformer
import chromadb

embedding_model = SentenceTransformer(Queryconfig.embedding_model)
client = chromadb.PersistentClient(path=Queryconfig.chroma_path)
collection = client.get_collection(Queryconfig.collection_name)

def run_rag(query):
    query_embedding = embedding_model.encode(query).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=3
    )

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]

    context = '\n'.join(docs for docs in documents)

    sources = [item for item in metadatas]
    
    return {
        "query": query,
        "context": context,
        "sources": sources
    }