import os
import sys
import json
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

# Add parent dir to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def embed_and_store(chunks_dir="chunks", persist_directory="vectordb", model="nomic-embed-text:latest"):
    """Load chunks, create embeddings, and store in ChromaDB."""
    
    print(f"Loading embedding model: {model}")
    embedder = OllamaEmbeddings(model=model)
    
    print(f"Reading chunks from: {chunks_dir}")
    documents = []
    
    for fn in os.listdir(chunks_dir):
        if not fn.endswith(".json"):
            continue
            
        filepath = os.path.join(chunks_dir, fn)
        print(f"  Processing: {fn}")
        
        with open(filepath, "r", encoding="utf8") as f:
            items = json.load(f)
            
        for it in items:
            doc = Document(
                page_content=it["page_content"],
                metadata=it.get("metadata", {})
            )
            documents.append(doc)
    
    print(f"\nTotal documents to embed: {len(documents)}")
    print("Creating embeddings and storing in ChromaDB...")
    print("(This may take 5-15 minutes depending on your CPU)")
    
    # Create vector store
    vectordb = Chroma.from_documents(
        documents=documents,
        embedding=embedder,
        persist_directory=persist_directory
    )
    
    print(f"\n✅ Success! Vector DB saved to: {persist_directory}")
    print(f"   Total chunks embedded: {len(documents)}")
    
    return vectordb

if __name__ == "__main__":
    # Change to project root
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.chdir(project_root)
    
    embed_and_store()
