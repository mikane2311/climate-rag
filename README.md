# Climate RAG — IPCC AR6 Intelligence System

> A fully local Retrieval-Augmented Generation (RAG) system for querying IPCC AR6 climate science reports using open-source LLMs, LangChain, and ChromaDB.

![Python](https://img.shields.io/badge/Python-3.10-blue?style=flat-square)
![LangChain](https://img.shields.io/badge/LangChain-1.2.15-green?style=flat-square)
![FastAPI](https://img.shields.io/badge/FastAPI-0.136.1-teal?style=flat-square)
![ChromaDB](https://img.shields.io/badge/ChromaDB-1.5.8-orange?style=flat-square)
![Ollama](https://img.shields.io/badge/Ollama-local-purple?style=flat-square)
![License](https://img.shields.io/badge/License-Academic-lightgrey?style=flat-square)

---

## Overview

This lab builds an end-to-end RAG pipeline that processes 260 pages of official IPCC AR6 reports into a searchable vector knowledge base, exposing a question-answering REST API with a custom web interface. All inference runs **entirely locally** — no external API calls, no data leaves the machine.

**Dataset:** 3 official IPCC AR6 PDFs → 1,234 text chunks → ChromaDB vector store  
**Stack:** Ollama · LangChain · ChromaDB · FastAPI · HTML/CSS/JS

---

## Architecture

```
┌─────────────────┐   POST /ask    ┌──────────────────────────────────────┐
│   Browser UI    │ ─────────────► │           FastAPI Backend            │
│   static/       │                │                                      │
│   ui.html       │ ◄───────────── │  Retriever (ChromaDB + Nomic)        │
└─────────────────┘  {answer,      │            ↓                         │
                      sources}     │  LCEL Chain (prompt | LLM | parser)  │
                                   │            ↓                         │
                                   │  Llama 3.2 (Ollama, local)           │
                                   └──────────────────────────────────────┘
```

**Ingestion pipeline (run once):**
```
data/*.pdf → ingest.py (chunk) → chunks/*.json → embeddings.py → vectordb/
```

---

## Project Structure

```
rag-ollama-ipcc/
├── data/                   # Source IPCC AR6 PDFs (not tracked)
│   ├── WGI_SPM.pdf         # WG1 Summary for Policymakers (32 pages)
│   ├── SYR_Full.pdf        # AR6 Synthesis Report — Full (186 pages)
│   └── SYR_SPM.pdf         # AR6 Synthesis Report — SPM (42 pages)
├── chunks/                 # Intermediate JSON chunks (not tracked)
├── vectordb/               # Persisted ChromaDB store (not tracked)
├── src/
│   ├── ingest.py           # PDF loading & text chunking
│   ├── embeddings.py       # Embedding generation & vector storage
│   └── app.py              # FastAPI backend (RAG endpoints + UI serving)
├── static/
│   └── ui.html             # Custom HTML/CSS/JS frontend
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Prerequisites

| Tool | Version | Notes |
|------|---------|-------|
| Python | 3.10+ | |
| Git | any | |
| Ollama | 0.9.6+ | [ollama.com](https://ollama.com) |
| Disk space | ~10 GB | models + vectordb |

---

## Setup & Reproduction

### 1. Clone & install

```bash
git clone https://github.com/mikane2311/rag-ollama-ipcc.git
cd rag-ollama-ipcc
python -m venv .venv
.venv\Scripts\Activate.ps1        # Windows
# source .venv/bin/activate       # Linux/macOS
pip install -r requirements.txt
```

### 2. Pull Ollama models

```bash
ollama pull llama3.2
ollama pull nomic-embed-text
```

### 3. Download IPCC datasets

Place the following PDFs in `data/`:

| File | Source |
|------|--------|
| `WGI_SPM.pdf` | [IPCC AR6 WG1 SPM](https://www.ipcc.ch/report/ar6/wg1/downloads/report/IPCC_AR6_WGI_SPM.pdf) |
| `SYR_Full.pdf` | [IPCC AR6 SYR Full](https://www.ipcc.ch/report/ar6/syr/downloads/report/IPCC_AR6_SYR_FullVolume.pdf) |
| `SYR_SPM.pdf` | [IPCC AR6 SYR SPM](https://www.ipcc.ch/report/ar6/syr/downloads/report/IPCC_AR6_SYR_SPM.pdf) |

### 4. Build the knowledge base

```bash
python src/ingest.py       # 260 pages → 1,234 chunks
python src/embeddings.py   # chunks → ChromaDB vector store
```

### 5. Run the API

```bash
$env:OLLAMA_KEEP_ALIVE="-1"                        # keep model loaded in RAM
uvicorn src.app:app --reload --port 8000
```

Open `http://localhost:8000` — the UI loads automatically.

---

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Serves the web UI |
| `GET` | `/health` | API status + chunk count |
| `POST` | `/ask` | RAG query |

**POST /ask**
```json
// Request
{ "question": "What does IPCC say about sea level rise?" }

// Response
{
  "answer": "According to IPCC AR6...",
  "sources": [
    { "source": "SYR_Full.pdf", "page": 46 },
    { "source": "WGI_SPM.pdf",  "page": 8  }
  ]
}
```

---

## Technical Specifications

| Parameter | Value |
|-----------|-------|
| Chat model | `llama3.2:latest` (3B params, 2.0 GB) |
| Embedding model | `nomic-embed-text:latest` (274 MB, 768-dim) |
| Chunk size | 1,000 characters |
| Chunk overlap | 200 characters (20%) |
| Retrieval | Top-4 similarity search |
| Vector store | ChromaDB (persistent) |
| Framework | LangChain LCEL |

---

## Example Queries

```
What is the main cause of climate change according to IPCC?
How much will sea levels rise by 2100?
What are the projected impacts of 1.5°C vs 2°C warming?
What adaptation strategies does IPCC recommend?
How do carbon emissions affect global temperature?
```

---

## Known Limitations

- **CPU-only inference** — ~45s query latency without GPU (down from ~3min with Mistral 7B)
- **No conversation memory** — each query is stateless; follow-up questions lack prior context
- **PDF table extraction** — tables and figures in source PDFs are not well-preserved as text
- **Single-user** — no authentication or rate limiting; not designed for concurrent load

---

## Academic Context

| | |
|---|---|
| **Institution** | INPT — Institut National des Postes et Télécommunications, Rabat, Morocco |
| **Program** | Data Engineering |
| **Course** | Local LLM deployment & RAG architecture lab |
| **Date** | April 2026 |
| **GitHub** | [@mikane2311](https://github.com/mikane2311) |

---

## License

Academic use only. IPCC reports are © IPCC and used here solely for educational purposes.
