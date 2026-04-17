import os
from dotenv import load_dotenv
from groq import Groq
from src.embeddings.vector_store import query_index

load_dotenv()

groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
CHAT_MODEL = "llama-3.3-70b-versatile"


def build_context(matches: list[dict]) -> str:
    """Format retrieved chunks into a context string for the LLM."""
    context_parts = []
    for i, match in enumerate(matches, 1):
        source = f"Page {match['page_number']} ({match['chunk_type']})"
        context_parts.append(f"[Source {i} — {source}]:\n{match['content']}")
    return "\n\n".join(context_parts)


def build_system_prompt() -> str:
    return """You are a helpful document assistant. You answer questions based strictly on the provided document context.

Rules:
- Only use information from the provided context to answer
- Always cite your sources by mentioning the page number
- If the answer involves an image or diagram, mention that
- If the context doesn't contain enough information, say so clearly
- Be concise but thorough
- Format your answer clearly"""


class RAGChain:
    def __init__(self):
        self.conversation_history = []
        print("RAG Chain initialized.")

    def ask(self, question: str, top_k: int = 5) -> dict:
        """
        Main method — takes a question, retrieves context,
        generates a cited answer, stores conversation history.
        """
        # Step 1 — retrieve relevant chunks
        print(f"\n  Retrieving top {top_k} chunks for query...")
        matches = query_index(question, top_k=top_k)

        if not matches:
            return {
                "answer": "I couldn't find relevant information in the document to answer your question.",
                "sources": [],
                "question": question
            }

        # Step 2 — build context from retrieved chunks
        context = build_context(matches)

        # Step 3 — build messages with conversation history
        messages = [
            {"role": "system", "content": build_system_prompt()}
        ]

        # Add previous conversation turns (last 6 turns = 3 exchanges)
        messages.extend(self.conversation_history[-6:])

        # Add current question with context
        user_message = f"""Context from the document:
{context}

Question: {question}

Please answer based on the context above and cite which page/source your answer comes from."""

        messages.append({"role": "user", "content": user_message})

        # Step 4 — generate answer with Groq
        print("  Generating answer...")
        response = groq_client.chat.completions.create(
            model=CHAT_MODEL,
            messages=messages,
            max_tokens=1000,
            temperature=0.2
        )

        answer = response.choices[0].message.content

        # Step 5 — store in conversation history
        self.conversation_history.append({"role": "user", "content": question})
        self.conversation_history.append({"role": "assistant", "content": answer})

        # Step 6 — build sources list
        sources = [
            {
                "page": m["page_number"],
                "type": m["chunk_type"],
                "score": m["score"],
                "preview": m["content"][:150]
            }
            for m in matches
        ]

        return {
            "answer": answer,
            "sources": sources,
            "question": question
        }

    def clear_history(self):
        """Reset conversation memory."""
        self.conversation_history = []
        print("Conversation history cleared.")


if __name__ == "__main__":
    print("Initializing RAG Chain...")
    rag = RAGChain()

    # Test questions
    questions = [
        "What is EcoPackAI and what problem does it solve?",
        "What does the system architecture look like?",
        "What technologies are used in this system?"
    ]

    for question in questions:
        print(f"\n{'='*60}")
        print(f"Q: {question}")
        print('='*60)
        result = rag.ask(question)
        print(f"\nA: {result['answer']}")
        print(f"\nSources used:")
        for s in result['sources'][:2]:
            print(f"  - Page {s['page']} ({s['type']}) | Score: {s['score']}")