import os

class Sharedconfig:
    embedding_model = "BAAI/bge-base-en-v1.5"
    chroma_path = "./chroma_db"
    collection_name = "papers"
    bm25_data_path = "./bm25_documents.json"

class Ingestconfig(Sharedconfig):
    chunk_size = 1000
    chunk_overlap = 100
    
class Queryconfig(Sharedconfig):
    llm_model = "Qwen/Qwen2.5-1.5B-Instruct"
    retrieve_top_k = 10
    rerank_top_k = 3
    max_new_tokens = 128
    temperature = 0.3
    do_sample = False