import os
import sys
import glob
import json
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Add parent dir to path so we can import from root if needed
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def load_and_split(pdf_path, chunk_size=1000, chunk_overlap=200):
    """Load PDF and split into chunks with overlap."""
    print(f"Loading: {pdf_path}")
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()
    
    print(f"  Total pages: {len(docs)}")
    
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    split_docs = splitter.split_documents(docs)
    print(f"  Chunks created: {len(split_docs)}")
    
    return split_docs

def main():
    # Go up one level to project root
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.chdir(project_root)
    
    os.makedirs("chunks", exist_ok=True)
    
    for p in glob.glob("data/*.pdf"):
        docs = load_and_split(p)
        
        out = [{
            "page_content": d.page_content,
            "metadata": d.metadata
        } for d in docs]
        
        fn = os.path.join("chunks", os.path.basename(p) + ".json")
        with open(fn, "w", encoding="utf8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        
        print(f"Saved: {fn}\n")

if __name__ == "__main__":
    main()