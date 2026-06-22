from config import Queryconfig
from app.rewriter import rewrite_query
import json
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
import chromadb

embedding_model = SentenceTransformer(Queryconfig.embedding_model)
client = chromadb.PersistentClient(path=Queryconfig.chroma_path)
collection = client.get_collection(Queryconfig.collection_name)

reranker = CrossEncoder("BAAI/bge-reranker-base")

with open(Queryconfig.bm25_data_path, "r", encoding="utf-8") as f:
    bm25_data = json.load(f)

bm25_documents = [item["text"] for item in bm25_data]
bm25_metadatas = [item["metadata"] for item in bm25_data]

tokenized_docs = [doc.split() for doc in bm25_documents]
bm25 = BM25Okapi(tokenized_docs)

def run_rag(query):
    retrieval_query = rewrite_query(query)

    query_embedding = embedding_model.encode(retrieval_query).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=Queryconfig.retrieve_top_k
    )

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]

    vector_candidates = [
        {
            "document": doc,
            "metadata": meta,
            "score": None,
            "retriever": "vector"
        }
        for doc, meta in zip(documents, metadatas)
    ]

    bm25_candidates = bm25_search(retrieval_query)

    candidates = vector_candidates + bm25_candidates

    unique = {}

    for item in candidates:
        meta = item["metadata"]
        key = (
            meta['source'],
            meta['page'],
            meta['chunk_id']
        )

        if key not in unique:
            unique[key] = item

    candidates = list(unique.values())

    pairs = [(retrieval_query, item["document"]) for item in candidates]

    scores = reranker.predict(pairs)

    reranked = sorted(
        zip(scores, candidates),
        reverse=True,
        key=lambda x: x[0]
    )

    top_docs = reranked[:Queryconfig.rerank_top_k]

    context = '\n'.join(item[1]["document"] for item in top_docs)

    sources = [item[1]["metadata"] for item in top_docs]
    
    print("Vector:", len(vector_candidates))
    print("BM25:", len(bm25_candidates))
    print("Merged:", len(candidates))

    return {
        "query": query,
        "retrieval_query": retrieval_query,
        "context": context,
        "sources": sources
    }

def bm25_search(query):
    tokenized_query = query.split()
    scores = bm25.get_scores(tokenized_query)

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )[:Queryconfig.retrieve_top_k]

    return [
        {
            "document": bm25_documents[i],
            "metadata": bm25_metadatas[i],
            "score": scores[i],
            "retriever": "bm25"
        }
        for i in ranked_indices
    ]