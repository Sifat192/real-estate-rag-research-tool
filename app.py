from __future__ import annotations

import streamlit as st
from real_estate_rag.rag import answer_question, index_urls, indexed_chunk_count

st.set_page_config(page_title="Real Estate Research Tool", page_icon="🏡", layout="wide")
st.title("🏡 Real Estate Research Tool")
st.caption("Research property listings and real-estate news with retrieval-augmented generation.")

def read_secret(name: str) -> str:
    try:
        return str(st.secrets.get(name, "")).strip()
    except Exception:
        return ""

with st.sidebar:
    st.header("Configuration")
    google_api_key = read_secret("GOOGLE_API_KEY")
    if not google_api_key:
        google_api_key = st.text_input("Gemini API key", type="password")
    scraper_api_key = read_secret("SCRAPER_API_KEY")
    st.caption("For Streamlit Cloud, add keys under App → Settings → Secrets.")
    st.divider()
    st.header("Research sources")
    urls = [st.text_input(f"Source URL {i}", placeholder="https://...") for i in range(1, 4)]
    process = st.button("Process URLs", type="primary", use_container_width=True)

if process:
    if not google_api_key:
        st.error("Add GOOGLE_API_KEY in Streamlit Secrets or enter it in the sidebar.")
    else:
        with st.status("Collecting and indexing source content…", expanded=True) as status:
            try:
                chunks, warnings = index_urls(urls, scraper_api_key=scraper_api_key)
                for warning in warnings:
                    st.warning(warning)
                if chunks:
                    st.session_state["indexed_urls"] = [u.strip() for u in urls if u.strip()]
                    st.session_state["chunk_count"] = len(chunks)
                    status.update(label=f"Indexed {len(chunks)} chunks.", state="complete", expanded=False)
                else:
                    status.update(label="No usable content was extracted.", state="error")
            except Exception as exc:
                status.update(label="Indexing failed.", state="error")
                st.exception(exc)

count = indexed_chunk_count()
if count:
    st.success(f"Knowledge base currently contains {count} indexed chunks.")
else:
    st.info("Add one or more source URLs in the sidebar and select **Process URLs**.")

st.divider()
st.subheader("Ask a research question")
question = st.text_input("Question", placeholder="Compare asking prices, locations, and market trends.")
if st.button("Generate answer", disabled=not bool(question.strip())):
    if not google_api_key:
        st.error("A Gemini API key is required.")
    elif not count:
        st.warning("Index at least one source before asking a question.")
    else:
        with st.spinner("Retrieving passages and generating an answer…"):
            try:
                answer, documents = answer_question(question, google_api_key)
                st.markdown(answer)
                sources = list(dict.fromkeys(d.metadata.get("source", "Unknown") for d in documents))
                if sources:
                    st.markdown("**Retrieved sources**")
                    for source in sources:
                        st.markdown(f"- [{source}]({source})")
                with st.expander("Inspect retrieved passages"):
                    for i, document in enumerate(documents, start=1):
                        st.markdown(f"**Passage {i}** · {document.metadata.get('source', 'Unknown')}")
                        st.write(document.page_content)
            except Exception as exc:
                st.error("The question could not be processed.")
                st.exception(exc)

st.caption("Answers are grounded in retrieved page text. Verify important figures against original sources.")
