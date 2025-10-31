import sys, glob
from pathlib import Path
from pypdf import PdfReader

from llama_index.core import (
    VectorStoreIndex,
    Settings,
    Document,
    StorageContext,
)
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
import chromadb

# --- Same PDF loading function ---
def load_pdf_as_docs(pdf_path: str):
    """Fast text extraction via pypdf."""
    print(f"Indexing PDF: {pdf_path}...")
    reader = PdfReader(pdf_path)
    docs = []
    for i, page in enumerate(reader.pages, 1):
        txt = page.extract_text() or ""
        if txt.strip():
            docs.append(
                Document(
                    text=txt,
                    metadata={"source": str(pdf_path), "page": i},
                )
            )
    
    if docs:
        return docs
    
    print(f"Warning: No extractable text found in {pdf_path}.")
    return []

# --- 1. Settings (Embed Model ONLY) ---
print("Setting up Embeddings...")
Settings.embed_model = HuggingFaceEmbedding(model_name="intfloat/e5-small-v2")

# --- 2. Connect to Storage ---
client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_or_create_collection("rag_demo")
vstore = ChromaVectorStore(chroma_collection=collection)
storage_context = StorageContext.from_defaults(vector_store=vstore)

# --- 3. Load Data ---
pdf_directory = Path("./pdf_docs")
all_pdf_docs = []
for pdf_file in pdf_directory.glob("*.pdf"):
    all_pdf_docs.extend(load_pdf_as_docs(str(pdf_file)))

if not all_pdf_docs:
    print("No PDF documents found. Exiting.")
    sys.exit()

print(f"Loaded {len(all_pdf_docs)} document pages from PDFs.")

# --- 4. Create and Store the Index ---
print("Creating and storing index... This may take a while.")
index = VectorStoreIndex.from_documents(
    all_pdf_docs, storage_context=storage_context
)

print("\n--- Index setup complete! ---")
print(f"Your index is saved in the './chroma_db' directory.")
print("You can now run 'query_agent.py' to chat with your data.")