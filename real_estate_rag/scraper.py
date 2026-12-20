from __future__ import annotations

import os
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup
from langchain_community.document_loaders import WebBaseLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def _validate_url(url: str) -> bool:
    parsed = urlparse(url)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def _html_to_text(html: str) -> str:
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "noscript"]):
        tag.decompose()
    return soup.get_text(separator="\n", strip=True)


def _scrape_listing(url: str, scraper_api_key: str = "") -> Document:
    if scraper_api_key:
        response = requests.get(
            "https://api.scraperapi.com",
            params={"api_key": scraper_api_key, "url": url, "render": "true"},
            timeout=60,
        )
    else:
        response = requests.get(
            url,
            headers={"User-Agent": "Mozilla/5.0 (compatible; RealEstateResearchTool/1.0)"},
            timeout=30,
        )
    response.raise_for_status()
    return Document(
        page_content=_html_to_text(response.text),
        metadata={"source": url, "publisher": urlparse(url).netloc, "doc_type": "listing"},
    )


def scrape_and_chunk_urls(
    urls: list[str], scraper_api_key: str = ""
) -> tuple[list[Document], list[str]]:
    """Fetch up to three URLs and split extracted text into retrievable chunks."""
    chunks: list[Document] = []
    warnings: list[str] = []
    article_docs: list[Document] = []
    listing_docs: list[Document] = []

    for raw_url in urls:
        url = raw_url.strip()
        if not url:
            continue
        if not _validate_url(url):
            warnings.append(f"Skipped invalid URL: {url}")
            continue

        domain = urlparse(url).netloc.lower()
        try:
            if "realtor.com" in domain:
                doc = _scrape_listing(url, scraper_api_key)
                if len(doc.page_content.strip()) > 100:
                    listing_docs.append(doc)
                else:
                    warnings.append(f"Little or no readable listing text was extracted from {url}.")
            else:
                loader = WebBaseLoader(
                    web_paths=[url],
                    header_template={"User-Agent": "Mozilla/5.0"},
                    requests_kwargs={"timeout": 30},
                )
                docs = loader.load()
                valid = [doc for doc in docs if len(doc.page_content.strip()) > 100]
                for doc in valid:
                    doc.metadata["publisher"] = domain
                    doc.metadata["doc_type"] = "article"
                if valid:
                    article_docs.extend(valid)
                else:
                    warnings.append(f"Little or no readable page text was extracted from {url}.")
        except Exception as exc:
            warnings.append(f"Could not scrape {url}: {exc}")

    if article_docs:
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks.extend(splitter.split_documents(article_docs))
    if listing_docs:
        splitter = RecursiveCharacterTextSplitter(
            separators=["\n\n", "\n", " "], chunk_size=600, chunk_overlap=50
        )
        chunks.extend(splitter.split_documents(listing_docs))

    return chunks, warnings
