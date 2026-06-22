from fastapi import FastAPI
from pydantic import BaseModel
from app.retriever import run_rag
from app.llm import generate

app = FastAPI()

class QuestionRequest(BaseModel):
    question: str

class AnswerResponse(BaseModel):
    answer: str
    retrieval_query: str
    sources: list

@app.post("/ask", response_model=AnswerResponse)
def ask(request: QuestionRequest):
    retrieved = run_rag(request.question)

    context = retrieved["context"]
    source = retrieved["sources"]

    messages = [
        {
            "role": "system",
            "content": "Answer only using the provided context. If the answer is not in the context, say you don't know."
        },
        {
            "role": "user",
            "content": f"""Context:
            {context}
Question:
{request.question}
"""
        }
    ]

    answer = generate(messages)

    return {
        "answer": answer,
        "retrieval_query": retrieved["retrieval_query"],
        "sources": source
    }

@app.get("/health")
def health():
    return {"status": "ok"}