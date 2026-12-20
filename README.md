# Real Estate Research Tool (RAG)

A Streamlit research assistant that ingests real-estate listings and market/news pages, stores text chunks in ChromaDB, retrieves relevant passages, and generates grounded answers with Gemini 2.5 Flash.

## Live demo

**Try the deployed application:** [Real Estate Research Tool](https://real-estate-rag-research-tool-2bufdbvnvctzlx4v4lydg6.streamlit.app/)

## AI-assisted development

This project was developed through an iterative, multi-assistant workflow:

- **Gemini:** Used during the initial implementation and development of the application.
- **ChatGPT:** Used in a later development pass for code review, debugging, refactoring, restructuring the codebase, and improving the application architecture and documentation.

The AI assistants supported the software-development process; they are not agents inside the deployed application. The application itself is a RAG pipeline, not a multi-agent system.

## Features

- Ingest up to three user-provided URLs per indexing run.
- Extract text from standard HTML pages with LangChain's `WebBaseLoader`.
- Use a request-based extraction path for Realtor.com pages, with optional ScraperAPI rendering.
- Split extracted text and embed it with `BAAI/bge-small-en-v1.5`.
- Store and retrieve chunks locally with ChromaDB.
- Generate answers with Gemini 2.5 Flash.
- Display source URLs and inspect retrieved passages.

## Project structure

```text
real-estate-rag-research-tool/
├── app.py
├── real_estate_rag/
│   ├── __init__.py
│   ├── scraper.py
│   └── rag.py
├── .streamlit/
│   └── config.toml
├── .env.example
├── .gitignore
├── LICENSE
├── requirements.txt
└── README.md
```

- `app.py`: Streamlit UI and application entry point.
- `real_estate_rag/scraper.py`: URL validation, extraction, and chunking.
- `real_estate_rag/rag.py`: embeddings, ChromaDB, retrieval, and Gemini generation.

## Run locally

Use Python 3.10 or newer.

```bash
git clone https://github.com/Sifat192/real-estate-rag-research-tool.git
cd real-estate-rag-research-tool
python -m venv .venv
```

Activate the environment:

**Windows PowerShell**
```powershell
.venv\\Scripts\\Activate.ps1
```

**macOS/Linux**
```bash
source .venv/bin/activate
```

Install and run:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

## API keys

The app reads keys from Streamlit Secrets. The Gemini key can also be entered in the sidebar.

For local use, create `.streamlit/secrets.toml`:

```toml
GOOGLE_API_KEY = "your_gemini_api_key"
SCRAPER_API_KEY = "your_scraperapi_key_optional"
```

The ScraperAPI key is optional. Never commit real keys, `.env`, or `.streamlit/secrets.toml`.

## Deploy to Streamlit Community Cloud

1. Push the repository to GitHub.
2. Open [Streamlit Community Cloud](https://share.streamlit.io/) and create an app.
3. Select this repository, the `main` branch, and `app.py` as the entry point.
4. Under **App → Settings → Secrets**, add:

   ```toml
   GOOGLE_API_KEY = "your_gemini_api_key"
   SCRAPER_API_KEY = "your_scraperapi_key_optional"
   ```

5. Deploy. Streamlit Cloud installs the dependencies from `requirements.txt`.

## Usage

1. Add one to three public source URLs in the sidebar.
2. Select **Process URLs** to fetch, split, embed, and index page content.
3. Enter a question and select **Generate answer**.
4. Review the generated response, source links, and retrieved passages.

## Limitations

- Scraping is not guaranteed. Websites can block requests, require JavaScript, use CAPTCHAs, or change their page structure.
- The general article path uses static HTML extraction; JavaScript-heavy pages may return little or no text.
- Realtor.com extraction may require ScraperAPI and remains subject to the site's access controls and terms.
- ChromaDB is stored in the local `chroma_db/` directory. Streamlit Community Cloud's local filesystem is not durable across rebuilds or restarts; re-index sources after a restart.
- A new successful indexing run replaces the existing collection.
- Generated answers can be incomplete or wrong. Verify important prices, rates, and property details against the original pages.

## Technology

Python · Streamlit · LangChain · Gemini 2.5 Flash · Hugging Face Sentence Transformers · ChromaDB · Beautiful Soup · Requests

## License

This project is licensed under the **MIT License**. See the [LICENSE](LICENSE) file for the full license text.