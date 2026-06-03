import os
from google import genai as google_genai
import chromadb
from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()

google_client = google_genai.Client(
    api_key=os.getenv("GEMINI_API_KEY"),
    http_options={"api_version": "v1"},
)
anthropic_client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

# Connect to the same ChromaDB you built in ingest.py
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_collection(name="documents")

def embed_query(text):
    """Embed the user's question using the same model used in ingest.py."""
    result = google_client.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
    )
    return result.embeddings[0].values

def retrieve_chunks(query, n_results=3):
    """Find the top-n most relevant chunks from ChromaDB."""
    query_embedding = embed_query(query)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        include=["documents", "metadatas", "distances"]
    )
    return results

def ask_claude(query, chunks):
    """Send retrieved chunks + question to Claude."""
    context = "\n\n---\n\n".join(chunks)
    
    prompt = f"""You are a helpful assistant. Answer the user's question using ONLY the context provided below.
If the answer isn't in the context, say "I don't have enough information to answer that."

CONTEXT:
{context}

QUESTION:
{query}
"""
    response = anthropic_client.messages.create(
        model="claude-sonnet-4-5",
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}]
    )
    return response.content[0].text

def main():
    print("RAG Query System ready. Type 'quit' to exit.\n")
    
    while True:
        query = input("Your question: ").strip()
        if query.lower() == "quit":
            break
        if not query:
            continue
        
        # Retrieve
        results = retrieve_chunks(query, n_results=3)
        chunks = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]
        
        # Show what was retrieved (great for learning/debugging)
        print("\n📚 Retrieved chunks:")
        for i, (chunk, meta, dist) in enumerate(zip(chunks, metadatas, distances)):
            print(f"  [{i+1}] From: {meta.get('source', 'unknown')} | Distance: {dist:.4f}")
            print(f"       Preview: {chunk[:100]}...")
        
        # Generate
        print("\n🤖 Claude's answer:")
        answer = ask_claude(query, chunks)
        print(answer)
        print("\n" + "="*50 + "\n")

if __name__ == "__main__":
    main()