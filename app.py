import os
from pathlib import Path
import streamlit as st
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableParallel
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI
from scraper import scrape_and_chunk_urls

# --- Load .env relative to this script (handles OneDrive / different working dirs) ---
ENV_PATH = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=ENV_PATH, override=True)

# --- Configuration ---
PERSIST_DIR = str(Path(__file__).resolve().parent / "chroma_db")
COLLECTION_NAME = "real_estate_research"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"

st.set_page_config(page_title="Real Estate Research Tool", layout="wide")


def get_api_key() -> str:
    raw = os.getenv("GOOGLE_API_KEY", "").strip().strip('"').strip("'")
    if not raw or raw == "YOUR_GOOGLE_API_KEY":
        raw = st.session_state.get("sidebar_google_api_key", "").strip()
    return raw


@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBED_MODEL)


def get_vector_store():
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=PERSIST_DIR,
    )


def format_docs(docs):
    return "\n\n".join(
        f"[Source: {doc.metadata.get('source', 'Unknown')}]\n{doc.page_content}"
        for doc in docs
    )


# --- Sidebar: API Key Fallback + 3 URL Inputs + Process Button ---
with st.sidebar:
    env_key_present = bool(
        os.getenv("GOOGLE_API_KEY", "").strip().strip('"').strip("'")
        and os.getenv("GOOGLE_API_KEY", "").strip() != "YOUR_GOOGLE_API_KEY"
    )
    if not env_key_present:
        st.text_input(
            "Gemini API Key (or set in .env)",
            type="password",
            key="sidebar_google_api_key",
        )
    else:
        st.caption("`.env` loaded: `GOOGLE_API_KEY` detected")

    st.header("Research Sources")
    url_1 = st.text_input("URL 1", placeholder="https://www.cnbc.com/...")
    url_2 = st.text_input("URL 2", placeholder="https://timesofindia.indiatimes.com/...")
    url_3 = st.text_input("URL 3", placeholder="https://www.realtor.com/...")
    process_clicked = st.button("Process URLs", type="primary", use_container_width=True)

# --- Main Pane: Title ---
st.title("Real Estate Research Tool")

if process_clicked:
    urls = [u.strip() for u in (url_1, url_2, url_3) if u.strip()]
    if not urls:
        st.sidebar.warning("Please enter at least one URL.")
    else:
        with st.status("Scraping, chunking, and embedding URLs...", expanded=True) as status:
            st.write("Fetching and cleaning web pages...")
            chunks, warnings = scrape_and_chunk_urls(urls)

            for w in warnings:
                st.warning(w)

            if not chunks:
                status.update(label="No usable text extracted.", state="error", expanded=True)
            else:
                st.write(f"Embedding {len(chunks)} chunks into ChromaDB...")
                vector_store = get_vector_store()
                vector_store.reset_collection()
                vector_store.add_documents(chunks)

                st.session_state["indexed_urls"] = urls
                st.session_state["chunk_count"] = len(chunks)
                status.update(
                    label=f"Ready! Indexed {len(chunks)} chunks from {len(urls)} URL(s).",
                    state="complete",
                    expanded=False,
                )

if "indexed_urls" in st.session_state:
    st.sidebar.success(
        f"Indexed {st.session_state.get('chunk_count', 0)} chunks "
        f"from {len(st.session_state['indexed_urls'])} URL(s)."
    )

# --- Main Pane: Question ---
st.subheader("Question")
query = st.text_input(
    "Question",
    placeholder="e.g., Compare mortgage rate forecasts, median listing prices, and market sentiment across these sources.",
    label_visibility="collapsed",
)

# --- Main Pane: Answer ---
st.subheader("Answer")

if query:
    api_key = get_api_key()
    if not api_key:
        st.error("Missing `GOOGLE_API_KEY`. Add it to `.env` next to `app.py` or paste it in the sidebar.")
        st.stop()

    vector_store = get_vector_store()
    if vector_store._collection.count() == 0:
        st.warning("No sources indexed yet. Paste up to 3 URLs in the sidebar and click **Process URLs**.")
    else:
        retriever = vector_store.as_retriever(search_kwargs={"k": 5})

        prompt = ChatPromptTemplate.from_template(
            """You are a senior real estate research analyst. Answer the question accurately using ONLY the retrieved context below.
Cite specific figures, locations, rates, or property details when available. If the context does not contain the answer, state that clearly.

Context:
{context}

Question: {question}"""
        )

        llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            temperature=0,
            api_key=api_key,
        )

        rag_chain_with_sources = RunnableParallel(
            {"docs": retriever, "question": RunnablePassthrough()}
        ).assign(
            answer=(
                lambda x: {"context": format_docs(x["docs"]), "question": x["question"]}
            )
            | prompt
            | llm
            | StrOutputParser()
        )

        with st.spinner("Analyzing retrieved real estate data..."):
            result = rag_chain_with_sources.invoke(query)
            st.write(result["answer"])

            sources = list(
                dict.fromkeys(d.metadata.get("source", "Unknown") for d in result["docs"])
            )
            if sources:
                st.caption("**Sources referenced:**")
                for src in sources:
                    st.markdown(f"- [{src}]({src})")

                with st.expander("Inspect retrieved chunks"):
                    for i, doc in enumerate(result["docs"], start=1):
                        st.markdown(f"**Chunk {i}** — `{doc.metadata.get('source', 'Unknown')}`")
                        st.text(doc.page_content)