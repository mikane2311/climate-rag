import os
import sys
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

app = FastAPI(title="Climate RAG API", version="1.0")

# ── Static UI ─────────────────────────────────────────────────
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/ui")
def ui():
    return FileResponse("static/ui.html")

# ── Configuration ─────────────────────────────────────────────
EMBEDDING_MODEL = "nomic-embed-text:latest"
LLM_MODEL = "llama3.2:latest"
VECTOR_DB_PATH = "vectordb"
CHUNK_COUNT = 4

# ── Load Vector DB & Retriever ───────────────────────────────
print("Loading embedding model...")
embedding_fn = OllamaEmbeddings(model=EMBEDDING_MODEL)

print("Loading vector database...")
vectordb = Chroma(
    persist_directory=VECTOR_DB_PATH,
    embedding_function=embedding_fn
)

retriever = vectordb.as_retriever(
    search_type="similarity",
    search_kwargs={"k": CHUNK_COUNT}
)

# ── Load LLM ─────────────────────────────────────────────────
print("Loading LLM...")
llm = ChatOllama(model=LLM_MODEL, temperature=0.0)

# ── Prompt Template ──────────────────────────────────────────
prompt = PromptTemplate.from_template(
    """You are a climate science assistant. Use the following context from IPCC reports to answer the question.
If the answer is not in the context, say "I don't have enough information to answer that."

Context:
{context}

Question: {question}

Answer:"""
)

# ── Helper ───────────────────────────────────────────────────
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# ── LCEL RAG Chain ───────────────────────────────────────────
def get_chain_with_sources(question: str):
    docs = retriever.invoke(question)
    context = format_docs(docs)
    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({"context": context, "question": question})
    return answer, docs

# ── API Models ───────────────────────────────────────────────
class QueryIn(BaseModel):
    question: str

class QueryOut(BaseModel):
    answer: str
    sources: list

# ── Endpoints ────────────────────────────────────────────────
@app.get("/")
def root():
    return {"message": "Climate RAG API is running", "model": LLM_MODEL}

@app.post("/ask", response_model=QueryOut)
def ask(q: QueryIn):
    print(f"Question received: {q.question}")
    answer, docs = get_chain_with_sources(q.question)
    sources = [doc.metadata for doc in docs]
    print(f"Answer generated ({len(answer)} chars)")
    return {"answer": answer, "sources": sources}

@app.get("/health")
def health():
    return {"status": "healthy", "chunks_indexed": vectordb._collection.count()}

# ── Run ──────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)