from baseline.retriever import run_rag
from baseline.llm import generate

def main():
    query = input("질문: ")
    
    retrieved = run_rag(query)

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
{query}
"""
        }
    ]

    answer = generate(messages)

    print("\n[Answer]")
    print(answer)

    print("\n[Source]")
    for s in source:
        print(
            f'{s["source"]} page {s["page"]} chunk_id {s["chunk_id"]}'
        )

if __name__ == "__main__":
    main()
