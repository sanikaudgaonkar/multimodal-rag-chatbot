import os
import time
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer
from src.ingestion.pdf_parser import DocumentChunk

load_dotenv()

pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "rag-chatbot")

print("Loading embedding model (first time downloads ~90MB)...")
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
print("Embedding model ready!")


def get_or_create_index():
    """Create Pinecone index if it doesn't exist."""
    existing_indexes = [i.name for i in pc.list_indexes()]

    if INDEX_NAME not in existing_indexes:
        print(f"  Creating Pinecone index: {INDEX_NAME}...")
        pc.create_index(
            name=INDEX_NAME,
            dimension=384,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1")
        )
        while not pc.describe_index(INDEX_NAME).status["ready"]:
            print("  Waiting for index to be ready...")
            time.sleep(2)
        print("  Index ready!")
    else:
        print(f"  Index '{INDEX_NAME}' already exists.")

    return pc.Index(INDEX_NAME)


def get_embedding(text: str) -> list[float]:
    """Get embedding vector locally using sentence-transformers."""
    text = text.replace("\n", " ").strip()
    if not text:
        text = "empty chunk"
    return embedding_model.encode(text).tolist()

def clear_index():
    """Delete all vectors from the index so old doc doesn't mix with new."""
    index = get_or_create_index()
    print("  Clearing old vectors from index...")
    index.delete(delete_all=True)
    print("  Index cleared.")

def upsert_chunks(chunks: list[DocumentChunk], batch_size: int = 50):
    """Embed all chunks and upsert into Pinecone."""
    index = get_or_create_index()
    total = len(chunks)
    print(f"  Embedding and upserting {total} chunks...")

    for i in range(0, total, batch_size):
        batch = chunks[i:i + batch_size]
        vectors = []

        for chunk in batch:
            embedding = get_embedding(chunk.content)
            vectors.append({
                "id": chunk.chunk_id,
                "values": embedding,
                "metadata": {
                    "content": chunk.content[:1000],
                    "chunk_type": chunk.chunk_type,
                    "page_number": chunk.page_number,
                    "source_file": chunk.source_file,
                    **chunk.metadata
                }
            })

        index.upsert(vectors=vectors)
        print(f"  Upserted batch {i // batch_size + 1} ({len(vectors)} chunks)")

    print(f"  Done! All {total} chunks stored in Pinecone.")


def query_index(query: str, top_k: int = 5) -> list[dict]:
    """Search Pinecone for the most relevant chunks to a query."""
    index = get_or_create_index()
    query_embedding = get_embedding(query)

    results = index.query(
        vector=query_embedding,
        top_k=top_k,
        include_metadata=True
    )

    matches = []
    for match in results.matches:
        matches.append({
            "score": round(match.score, 4),
            "content": match.metadata.get("content", ""),
            "chunk_type": match.metadata.get("chunk_type", ""),
            "page_number": match.metadata.get("page_number", 0),
            "source_file": match.metadata.get("source_file", ""),
        })

    return matches


if __name__ == "__main__":
    from src.ingestion.pdf_parser import parse_document
    from src.ingestion.image_describer import describe_all_images

    pdf_path = "data/uploads/AI Framework for Sustainable Packaging Design and Material Optimization .pdf"

    print("\nStep 1 — Parsing PDF...")
    result = parse_document(pdf_path)

    print("\nStep 2 — Describing images...")
    image_chunks = describe_all_images(
        result["image_records"],
        result["text_chunks"]
    )

    print("\nStep 3 — Upserting all chunks into Pinecone...")
    all_chunks = result["text_chunks"] + image_chunks
    print(f"  Total chunks to embed: {len(all_chunks)}")
    upsert_chunks(all_chunks)

    print("\nStep 4 — Testing search...")
    query = "What is the system architecture of EcoPackAI?"
    print(f"  Query: '{query}'")
    matches = query_index(query, top_k=3)

    print(f"\n  Top {len(matches)} results:")
    for i, match in enumerate(matches, 1):
        print(f"\n  [{i}] Score: {match['score']} | Type: {match['chunk_type']} | Page: {match['page_number']}")
        print(f"      {match['content'][:200]}...")