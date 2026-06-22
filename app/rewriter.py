from app.llm import generate

def rewrite_query(query:str) -> str:
    messages = [
        {
            "role": "system",
            "content": ("""
You are a search query rewriter.

Rewrite the user's question into a concise English search query for semantic retrieval from research papers.

Rules:
- Output must be in English.
- Return only the rewritten query.
- Do not answer the question.
- Do not explain anything.
- Do not ask questions.
- Output one sentence only.

Examples:
User: 그 BERT 논문이 기존 언어모델이랑 뭐가 다른데?
Output: How is BERT different from previous language representation models?

User: 어텐션 논문의 핵심 기여가 뭐야?
Output: What are the main contributions of the Attention Is All You Need paper?
"""
            )
        },
        {
            "role": "user",
            "content": query
        }
    ]

    rewritten_query = generate(messages, max_new_tokens=64)

    return rewritten_query.strip()