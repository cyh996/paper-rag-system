import glob
import json
import chromadb
from sentence_transformers import SentenceTransformer
from config import Ingestconfig
from data_pipeline.loaders import load_pdf
from data_pipeline.chunk import text_chunk

def main():
    client = chromadb.PersistentClient(path=Ingestconfig.chroma_path)
    collection = client.get_or_create_collection(Ingestconfig.collection_name)
    embedding_model = SentenceTransformer(Ingestconfig.embedding_model)

    pdf_files = glob.glob("./data/*.pdf")

    documents = []
    embeddings = []
    meta_datas= []
    ids = []
    bm25_data = []

    for file_path in pdf_files:
        pdf = load_pdf(file_path)

        for page_data in pdf:
            page_num = page_data['page']
            page_text = page_data['text']
            pdf_name = page_data['source']

            chunks = text_chunk(page_text, Ingestconfig.chunk_size, Ingestconfig.chunk_overlap)

            for chunk_idx, chunk in enumerate(chunks):
                id = f"doc_{pdf_name}_p{page_num}_c{chunk_idx}"

                embedding_vector = embedding_model.encode(chunk).tolist()

                documents.append(chunk)
                embeddings.append(embedding_vector)
                meta_datas.append({
                    "source": pdf_name, 
                    "page": page_num, 
                    "chunk_id": chunk_idx
                })
                ids.append(id)
        
    collection.add(
        documents=documents,
        embeddings=embeddings,
        metadatas=meta_datas,
        ids=ids
    )

    for doc, meta, doc_id in zip(documents, meta_datas, ids):
        bm25_data.append({
            "id": doc_id,
            "text": doc,
            "metadata": meta
        })

    with open(Ingestconfig.bm25_data_path, "w", encoding="utf-8") as f:
        json.dump(bm25_data, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    main()