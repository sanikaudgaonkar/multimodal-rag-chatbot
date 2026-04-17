import base64
import os
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq
from src.ingestion.pdf_parser import DocumentChunk

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))


def encode_image_to_base64(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def describe_image(image_path: str, context: str = "") -> str:
    base64_image = encode_image_to_base64(image_path)
    ext = Path(image_path).suffix.lower()

    mime_types = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp"
    }
    mime_type = mime_types.get(ext, "image/jpeg")

    prompt = "You are analyzing an image extracted from a document. Describe this image in detail — include any text, data, charts, diagrams, or visual elements you see. Be thorough so the description can be used to answer questions about this image later."

    if context:
        prompt += f"\n\nContext from the surrounding page: {context[:500]}"

    response = client.chat.completions.create(
        model="meta-llama/llama-4-scout-17b-16e-instruct",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{mime_type};base64,{base64_image}"
                        }
                    }
                ]
            }
        ],
        max_tokens=500
    )

    return response.choices[0].message.content


def describe_all_images(image_records: list, text_chunks: list) -> list[DocumentChunk]:
    described_chunks = []

    for record in image_records:
        image_path = record["image_path"]
        page_number = record["page_number"]
        source_file = record["source_file"]

        page_context = ""
        for chunk in text_chunks:
            if chunk.page_number == page_number:
                page_context += chunk.content + " "

        print(f"  Describing image: {record['filename']} (page {page_number})...")

        try:
            description = describe_image(image_path, context=page_context)

            chunk_id = f"{source_file}_p{page_number}_img_{record['filename']}"
            chunk = DocumentChunk(
                chunk_id=chunk_id,
                content=f"[IMAGE on page {page_number}]: {description}",
                chunk_type="image_description",
                page_number=page_number,
                source_file=source_file,
                metadata={
                    "page": page_number,
                    "type": "image_description",
                    "image_path": image_path,
                    "filename": record["filename"]
                }
            )
            described_chunks.append(chunk)
            print(f"    Done — {len(description)} characters")

        except Exception as e:
            print(f"    Failed to describe {record['filename']}: {e}")

    return described_chunks


if __name__ == "__main__":
    from src.ingestion.pdf_parser import parse_document

    pdf_path = "data/uploads/AI Framework for Sustainable Packaging Design and Material Optimization .pdf"
    print("Step 1 — Parsing PDF...")
    result = parse_document(pdf_path)

    print("\nStep 2 — Describing images with Groq (free)...")
    image_chunks = describe_all_images(
        result["image_records"],
        result["text_chunks"]
    )

    print(f"\nDone! Got {len(image_chunks)} image description chunks")
    if image_chunks:
        print("\nDescription preview:")
        print(image_chunks[0].content[:400])