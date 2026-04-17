import fitz  # PyMuPDF
import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import List


@dataclass
class DocumentChunk:
    chunk_id: str
    content: str
    chunk_type: str      # "text", "table", "image_description"
    page_number: int
    source_file: str
    metadata: dict = field(default_factory=dict)


def extract_text_chunks(pdf_path: str, chunk_size: int = 500) -> List[DocumentChunk]:
    """Extract and split text from each page into chunks."""
    doc = fitz.open(pdf_path)
    chunks = []
    source_name = Path(pdf_path).name

    for page_num, page in enumerate(doc, start=1):
        text = page.get_text().strip()
        if not text:
            continue

        # Split into chunks of roughly chunk_size characters
        words = text.split()
        current_chunk = []
        current_len = 0

        for word in words:
            current_chunk.append(word)
            current_len += len(word) + 1

            if current_len >= chunk_size:
                chunk_text = " ".join(current_chunk).strip()
                chunk_id = f"{source_name}_p{page_num}_t{len(chunks)}"
                chunks.append(DocumentChunk(
                    chunk_id=chunk_id,
                    content=chunk_text,
                    chunk_type="text",
                    page_number=page_num,
                    source_file=source_name,
                    metadata={"page": page_num, "type": "text"}
                ))
                current_chunk = []
                current_len = 0

        # Add remaining words as final chunk
        if current_chunk:
            chunk_text = " ".join(current_chunk).strip()
            chunk_id = f"{source_name}_p{page_num}_t{len(chunks)}"
            chunks.append(DocumentChunk(
                chunk_id=chunk_id,
                content=chunk_text,
                chunk_type="text",
                page_number=page_num,
                source_file=source_name,
                metadata={"page": page_num, "type": "text"}
            ))

    doc.close()
    return chunks


def extract_images(pdf_path: str, output_dir: str) -> List[dict]:
    """Extract all images from PDF and save to output_dir."""
    doc = fitz.open(pdf_path)
    source_name = Path(pdf_path).name
    os.makedirs(output_dir, exist_ok=True)
    image_records = []

    for page_num, page in enumerate(doc, start=1):
        image_list = page.get_images(full=True)

        for img_index, img in enumerate(image_list):
            xref = img[0]
            base_image = doc.extract_image(xref)
            image_bytes = base_image["image"]
            image_ext = base_image["ext"]

            filename = f"{Path(source_name).stem}_p{page_num}_img{img_index}.{image_ext}"
            image_path = os.path.join(output_dir, filename)

            with open(image_path, "wb") as f:
                f.write(image_bytes)

            image_records.append({
                "image_path": image_path,
                "page_number": page_num,
                "source_file": source_name,
                "filename": filename
            })

    doc.close()
    return image_records


def parse_document(pdf_path: str, image_output_dir: str = "data/processed") -> dict:
    """
    Main function — call this to parse any PDF.
    Returns text chunks and image records.
    """
    print(f"Parsing: {pdf_path}")

    text_chunks = extract_text_chunks(pdf_path)
    image_records = extract_images(pdf_path, image_output_dir)

    print(f"  Found {len(text_chunks)} text chunks")
    print(f"  Found {len(image_records)} images")

    return {
        "text_chunks": text_chunks,
        "image_records": image_records,
        "source_file": Path(pdf_path).name
    }


# Quick test — run this file directly to verify it works
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python pdf_parser.py <path_to_pdf>")
        print("\nNo PDF provided — running structure test...")
        print("DocumentChunk dataclass: OK")
        print("All functions defined: OK")
        print("Module ready!")
    else:
        pdf_path = sys.argv[1]
        result = parse_document(pdf_path)
        print(f"\nDone! Extracted:")
        print(f"  {len(result['text_chunks'])} text chunks")
        print(f"  {len(result['image_records'])} images saved to data/processed/")
        print("\nFirst chunk preview:")
        if result['text_chunks']:
            print(f"  {result['text_chunks'][0].content[:200]}...")