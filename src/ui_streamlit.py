import streamlit as st
import requests

# ── Configuration ─────────────────────────────────────────────
API_URL = "http://localhost:8000/ask"

# ── Page Setup ────────────────────────────────────────────────
st.set_page_config(
    page_title="Climate RAG Chatbot",
    page_icon="🌍",
    layout="centered"
)

# ── Header ────────────────────────────────────────────────────
st.title("🌍 Climate RAG Chatbot")
st.subheader("Ask questions about IPCC AR6 Climate Reports")
st.markdown("""
    Powered by **Mistral 7B** + **Nomic Embeddings** + **ChromaDB**
    
    *All processing is local — no data leaves your machine*
""")
st.divider()

# ── Input ─────────────────────────────────────────────────────
question = st.text_input(
    "Your question:",
    placeholder="e.g., What does IPCC say about sea level rise?"
)

# ── Ask Button ────────────────────────────────────────────────
if st.button("🔍 Ask", type="primary") and question:
    with st.spinner("Searching IPCC reports and generating answer..."):
        try:
            response = requests.post(API_URL, json={"question": question}, timeout=300)
            response.raise_for_status()
            data = response.json()

            # Display answer
            st.success("Answer generated!")
            st.markdown("### 📝 Answer")
            st.write(data["answer"])

            # Display sources
            st.markdown("### 📚 Sources")
            seen = set()
            for i, src in enumerate(data["sources"], 1):
                source_file = src.get("source", "Unknown").replace("data\\", "")
                page = src.get("page_label", src.get("page", "N/A"))
                key = f"{source_file}-{page}"

                if key not in seen:
                    seen.add(key)
                    st.markdown(f"{i}. **{source_file}** — Page {page}")

            st.divider()
            st.caption(f"Retrieved {len(data['sources'])} relevant chunks from vector database")

        except requests.exceptions.ConnectionError:
            st.error("❌ Cannot connect to API. Make sure the backend is running: `uvicorn src.app:app --port 8000`")
        except Exception as e:
            st.error(f"❌ Error: {str(e)}")

# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.header("ℹ️ About")
    st.markdown("""
    **Dataset:** 3 IPCC AR6 Reports
    - WGI Summary for Policymakers
    - AR6 Synthesis Report (Full)
    - AR6 Synthesis Report (SPM)
    
    **Total:** 260 pages → 1,234 chunks
    
    **Tech Stack:**
    - 🦙 Ollama (Mistral 7B)
    - 🔗 LangChain
    - 📊 ChromaDB
    - ⚡ FastAPI
    - 🎈 Streamlit
    """)

    st.divider()
    st.header("💡 Example Questions")
    st.markdown("""
    - What is the main cause of climate change?
    - How much will sea levels rise by 2100?
    - What are the impacts of 1.5°C vs 2°C warming?
    - What does IPCC recommend for adaptation?
    - How do carbon emissions affect global temperature?
    """)
