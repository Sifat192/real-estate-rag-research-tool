from __future__ import annotations

from pathlib import Path
import streamlit as st
from langchain_chroma import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from real_estate_rag.scraper import scrape_and_chunk_urls

PERSIST_DIR = Path(__file__).resolve().parent.parent / "chroma_db"
COLLECTION_NAME = "real_estate_research"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"


@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


@st.cache_resource
def get_vector_store():
    PERSIST_DIR.mkdir(parents=True, exist_ok=True)
    return Chroma(collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(), persist_directory=str(PERSIST_DIR))


def index_urls(urls: list[str], scraper_api_key: str = ""):
    cleaned = [url.strip() for url in urls if url and url.strip()]
    if len(cleaned) > 3:
        raise ValueError("A maximum of three source URLs is supported.")
    chunks, warnings = scrape_and_chunk_urls(cleaned, scraper_api_key)
    if chunks:
        store = get_vector_store()
        store.reset_collection()
        store.add_documents(chunks)
    return chunks, warnings


def indexed_chunk_count() -> int:
    try:
        return int(get_vector_store()._collection.count())
    except Exception:
        return 0


def _format_docs(docs) -> str:
    return "\n\n".join(
        f"[Source: {doc.metadata.get('source', 'Unknown')}]\n{doc.page_content}" for doc in docs)


def answer_question(question: str, google_api_key: str):
    retriever = get_vector_store().as_retriever(search_kwargs={"k": 5})
    prompt = ChatPromptTemplate.from_template(
        """You are a real-estate research analyst. Answer using only the retrieved context.
Use specific figures and locations when present. Cite source URLs inline where useful.
If the context does not support an answer, say so. Do not invent missing facts.

Context:
{context}

Question: {question}""")
    model = ChatGoogleGenerativeAI(model="gemini-2.5-flash",
        temperature=0, google_api_key=google_api_key)
    chain = RunnableParallel({"docs": retriever, "question": RunnablePassthrough()}).assign(
        answer=(lambda x: {"context": _format_docs(x["docs"]), "question": x["question"]})
        | prompt | model | StrOutputParser())
    result = chain.invoke(question)
    return result["answer"], result["docs"]
