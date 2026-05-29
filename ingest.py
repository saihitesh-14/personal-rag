import os
from google import genai as google_genai
from pathlib import Path
from pypdf import PdfReader
import chromadb
from dotenv import load_dotenv

load_dotenv()



def extract_text_from_pdf(pdf_path):
    """Pull all text out of a PDF file."""
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"
    return text

def chunk_text(text, chunk_size=500, overlap=50):
    """Split text into overlapping chunks of ~500 words."""
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = " ".join(words[i:i + chunk_size])
        chunks.append(chunk)
        i += chunk_size - overlap
    return chunks

# Initialize new Gemini client (put this at module level, after load_dotenv())
google_client = google_genai.Client(
    api_key=os.getenv("GEMINI_API_KEY"),
    http_options={"api_version": "v1"}
)

def get_embedding(text):
    """Turn a chunk of text into a vector using Gemini."""
    result = google_client.models.embed_content(
        model="gemini-embedding-001",
        contents=text
    )
    return result.embeddings[0].values

def ingest_pdfs(data_folder="data"):
    # Connect to (or create) the local vector database
    client = chromadb.PersistentClient(path="chroma_db")
    collection = client.get_or_create_collection("documents")

    pdf_files = list(Path(data_folder).glob("*.pdf"))

    if not pdf_files:
        print("❌ No PDFs found in data/ folder. Add some PDFs and try again.")
        return

    total_chunks = 0

    for pdf_path in pdf_files:
        print(f"Processing {pdf_path.name}...")
        text = extract_text_from_pdf(pdf_path)
        chunks = chunk_text(text)

        for i, chunk in enumerate(chunks):
            embedding = get_embedding(chunk)
            collection.add(
                embeddings=[embedding],
                documents=[chunk],
                metadatas=[{"filename": pdf_path.name, "chunk_id": i}],
                ids=[f"{pdf_path.stem}_chunk_{i}"]
            )
            total_chunks += 1

        print(f"  → {len(chunks)} chunks ingested from {pdf_path.name}")

    print(f"\n✅ Done! Ingested {total_chunks} total chunks from {len(pdf_files)} PDFs.")

if __name__ == "__main__":
    ingest_pdfs()