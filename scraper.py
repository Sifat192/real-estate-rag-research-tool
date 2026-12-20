import os
import requests
from urllib.parse import urlparse
from bs4 import BeautifulSoup
from langchain_core.documents import Document
from langchain_community.document_loaders import WebBaseLoader, PlaywrightURLLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


def _clean_html_to_text(html: str, selectors: list[str] | None = None) -> str:
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "noscript"]):
        tag.decompose()

    if selectors:
        extracted = []
        for sel in selectors:
            for node in soup.select(sel):
                text = node.get_text(separator="\n", strip=True)
                if text:
                    extracted.append(text)
        if extracted:
            return "\n\n".join(extracted)

    return soup.get_text(separator="\n", strip=True)


def _scrape_realtor(url: str) -> Document:
    """Routes Realtor.com through ScraperAPI (if key is set) to bypass CAPTCHAs."""
    api_key = os.getenv("SCRAPER_API_KEY")
    if api_key:
        resp = requests.get(
            "https://api.scraperapi.com",
            params={"api_key": api_key, "url": url, "render": "true"},
            timeout=60,
        )
        resp.raise_for_status()
        html = resp.text
    else:
        resp = requests.get(
            url,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
                )
            },
            timeout=30,
        )
        resp.raise_for_status()
        html = resp.text

    text = _clean_html_to_text(
        html,
        selectors=[
            '[data-testid="result-card"]',
            '[data-label="pc-price"]',
            '[data-label="pc-address"]',
            '[data-testid="ldp-list-price"]',
            '[data-testid="ldp-address"]',
            '[data-testid="ldp-description"]',
        ],
    )
    return Document(
        page_content=text,
        metadata={"source": url, "publisher": "Realtor.com", "doc_type": "listing"},
    )


def _scrape_playwright(url: str) -> list[Document]:
    """Renders JS-heavy news pages (e.g., CNBC) using headless Chromium."""
    loader = PlaywrightURLLoader(
        urls=[url],
        remove_selectors=["header", "footer", "nav", "aside", ".ad-container"],
        headless=True,
        timeout=45000,
        wait_until="domcontentloaded",
    )
    docs = loader.load()
    domain = urlparse(url).netloc
    for d in docs:
        d.metadata["publisher"] = domain
        d.metadata["doc_type"] = "article"
    return docs


def _scrape_static(url: str) -> list[Document]:
    """Fast static HTML loader for TOI and standard financial news articles."""
    loader = WebBaseLoader(
        web_paths=[url],
        header_template={"User-Agent": "Mozilla/5.0"},
    )
    docs = loader.load()
    domain = urlparse(url).netloc
    for d in docs:
        d.metadata["publisher"] = domain
        d.metadata["doc_type"] = "article"
    return docs


def scrape_and_chunk_urls(urls: list[str]) -> tuple[list[Document], list[str]]:
    """
    Scrapes each URL using the right strategy and splits into source-appropriate chunks.
    Returns (chunks, warnings).
    """
    article_docs: list[Document] = []
    listing_docs: list[Document] = []
    warnings: list[str] = []

    for url in urls:
        domain = urlparse(url).netloc.lower()
        try:
            if "realtor.com" in domain:
                doc = _scrape_realtor(url)
                if len(doc.page_content.strip()) > 100:
                    listing_docs.append(doc)
                else:
                    warnings.append(f"Blocked or empty content from {url} (try setting SCRAPER_API_KEY).")
            elif "cnbc.com" in domain:
                docs = _scrape_playwright(url)
                valid = [d for d in docs if len(d.page_content.strip()) > 100]
                if valid:
                    article_docs.extend(valid)
                else:
                    warnings.append(f"Could not extract readable article text from {url}.")
            else:
                docs = _scrape_static(url)
                valid = [d for d in docs if len(d.page_content.strip()) > 100]
                if valid:
                    article_docs.extend(valid)
                else:
                    warnings.append(f"Could not extract readable article text from {url}.")
        except Exception as e:
            warnings.append(f"Failed to load {url}: {e}")

    chunks: list[Document] = []

    # Larger chunks for macro/news commentary (CNBC, TOI)
    if article_docs:
        article_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
        )
        chunks.extend(article_splitter.split_documents(article_docs))

    # Tighter, boundary-preserving chunks for property listings (Realtor.com)
    if listing_docs:
        listing_splitter = RecursiveCharacterTextSplitter(
            separators=["\n\n", "\n", " "],
            chunk_size=600,
            chunk_overlap=50,
        )
        chunks.extend(listing_splitter.split_documents(listing_docs))

    return chunks, warnings