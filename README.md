# Research Paper RAG System

## Overview

This project implements an advanced Retrieval-Augmented Generation (RAG) system for question answering over research papers.

The system retrieves relevant passages from research papers using vector search and BM25 retrieval, reranks the retrieved documents using a cross-encoder reranker, and generates answers with a Large Language Model (LLM).

To improve retrieval quality, Query Rewrite, Hybrid Search, and Reranking techniques were applied and evaluated against a baseline RAG pipeline.

The application is served through FastAPI and containerized with Docker. The service is deployed on Kubernetes for scalable deployment and operation.

## Technologies Used

- Qwen2.5-1.5B-Instruct
- BAAI/bge-base-en-v1.5
- BAAI/bge-reranker-base
- ChromaDB
- rank-bm25
- FastAPI
- Pydantic
- Transformers
- Sentence Transformers
- PyTorch
- Docker
- Kubernetes
- GitHub Actions

## Architecture

```text
Research Papers (PDF)
↓
PDF Loader
↓
Text Chunking
↓
Embedding Generation
↓
ChromaDB Vector Store

User Question
↓
Query Rewrite
↓
Hybrid Retrieval
├── Vector Search (ChromaDB)
└── BM25 Search
↓
Candidate Merge
↓
Reranker
↓
Context Construction
↓
Qwen2.5 Generation
↓
FastAPI Response
```

## Project Structure

```text
paper-rag-system/

├── app/
│   ├── api.py
│   ├── llm.py
│   ├── retriever.py
│   └── rewriter.py
│
├── baseline/
│   ├── llm.py
│   ├── retriever.py
│   └── main.py
│
├── data_pipeline/
│   ├── loaders.py
│   ├── chunk.py
│   └── ingest.py
│
├── chroma_db/
├── data/
├── k8s/
│   ├── namespace.yaml
│   ├── deployment.yaml
│   └── service.yaml
│
├── bm25_documents.json
├── config.py
├── Dockerfile
└── README.md
```

### Components

- `app/` : Advanced RAG pipeline implementation
- `baseline/` : Baseline RAG pipeline used for evaluation
- `data_pipeline/` : PDF loading, chunking, embedding, and indexing
- `chroma_db/` : ChromaDB vector database
- `data/` : Research paper PDFs
- `k8s/` : Kubernetes deployment manifests

## Features

### Query Rewrite

Rewrites user questions into optimized retrieval queries before searching the document collection.

### Hybrid Search

Combines:

- Dense Retrieval (Embedding + ChromaDB)
- Sparse Retrieval (BM25)

to improve recall.

### Reranking

Uses BGE Cross Encoder Reranker to reorder retrieved candidates and improve retrieval precision.

### FastAPI Service

Provides a REST API endpoint for question answering.

### Docker Deployment

Containerized application for reproducible deployment.

### Kubernetes Deployment

Deployment and Service resources used for orchestration and operation.


## Evaluation

10 manually created research-paper-based questions from the BERT, Transformer, and ResNet papers were used to evaluate retrieval and answer quality.

Two RAG pipelines were compared:

- Baseline RAG
- Advanced RAG (Query Rewrite + Hybrid Search + Reranker)

### Evaluation Result

| Pipeline | Score |
|-----------|--------|
| Baseline RAG | 16 / 20 |
| Advanced RAG | 17 / 20 |

The advanced pipeline demonstrated more consistent retrieval quality through Query Rewrite, Hybrid Search, and Reranking, resulting in improved answer relevance and document selection.

### Findings

- Query Rewrite improved retrieval quality for several questions.
- Hybrid Search increased document recall by combining vector search and BM25 retrieval.
- Reranking improved document ordering and context relevance.
- Some retrieval failures still occurred due to cross-document retrieval among multiple research papers.

## Running the Project

### 1. Generate Vector Database

```bash
python -m data_pipeline.ingest
```

### 2. Run FastAPI

```bash
uvicorn app.api:app --reload
```

### 3. Open API Docs

- http://localhost:8000/docs

## API

### POST /ask

### Request

```json
{
  "question": "What is BERT?"
}
```

### Response

```json
{
  "query": "What is BERT?",
  "retrieval_query": "...",
  "context": "...",
  "sources": [...]
}
```

## Docker

Build image:

```bash
docker build -t paper-rag-api .
```

Run container:

```bash
docker run -p 8000:8000 paper-rag-api
```

## Kubernetes

Deployment and Service resources were used to deploy the application on Kubernetes.

Features:

- Namespace
- Deployment
- Service
- Resource Requests/Limits
- Readiness Probe

The readiness probe prevents traffic from being routed to the application before model loading and API initialization are completed.

Example:

```bash
kubectl apply -f k8s/
```

### CI

GitHub Actions was used to automatically build and push Docker images to Docker Hub whenever changes were pushed to the main branch.

## Future Improvements

- Metadata Filtering
- Document Routing
- Multi-Query Retrieval
- Parent-Child Retrieval
- Agent-based Tool Routing
- LLM Monitoring and Evaluation