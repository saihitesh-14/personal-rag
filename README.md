# Personal RAG System

## What it does
Ingests PDFs, chunks them, embeds with Gemini, stores in ChromaDB.

## How to run
1. Add PDFs to data/
2. Create .env with GEMINI_API_KEY and ANTHROPIC_API_KEY
3. pip install -r requirements.txt
4. python ingest.py

## Stack
Python, pypdf, google-genai, ChromaDB, Anthropic Claude

## What I learned
- How chunking splits documents into retrievable pieces
- How embeddings turn text into vectors a database can search
- How to debug API version mismatches and deprecated models# personal-rag
