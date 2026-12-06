"""Core logic of doc-qa-rag: load, split, embed, store, retrieve, answer.

Kept deliberately small and readable. LangChain is used for the
document pipeline (splitting, embeddings, vector store); the Anthropic
SDK is called directly for generation so that token usage and cost
stay fully transparent.
"""

import hashlib
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

SUPPORTED_SUFFIXES = {".pdf", ".txt", ".md"}


# ---------------------------------------------------------------- settings

@dataclass
class Settings:
    db_dir: str = os.getenv("DB_DIR", ".chroma")
    collection: str = os.getenv("COLLECTION", "docs")
    embed_model: str = os.getenv(
        "EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
    llm_model: str = os.getenv("LLM_MODEL", "claude-haiku-5-5")
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "800"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "100"))
    top_k: int = int(os.getenv("TOP_K", "4"))
    max_answer_tokens: int = int(os.getenv("MAX_ANSWER_TOKENS", "600"))
    # Prices change, so they are configured, not hard-coded (USD per 1M tokens).
    price_in: Optional[float] = (
        float(os.environ["PRICE_INPUT_PER_MTOK"]) if os.getenv("PRICE_INPUT_PER_MTOK") else None
    )
    price_out: Optional[float] = (
        float(os.environ["PRICE_OUTPUT_PER_MTOK"]) if os.getenv("PRICE_OUTPUT_PER_MTOK") else None
    )


# ------------------------------------------------------------ load + split

def load_documents(folder: str) -> List[Document]:
    """Read all PDF, TXT and MD files in a folder (recursively).

    PDFs are read page by page so that answers can cite the page number.
    """
    docs: List[Document] = []
    for path in sorted(Path(folder).rglob("*")):
        if path.suffix.lower() not in SUPPORTED_SUFFIXES or not path.is_file():
            continue
        if path.suffix.lower() == ".pdf":
            from pypdf import PdfReader

            reader = PdfReader(str(path))
            for number, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                if text.strip():
                    docs.append(Document(page_content=text,
                                         metadata={"source": path.name, "page": number}))
        else:
            text = path.read_text(encoding="utf-8", errors="ignore")
            if text.strip():
                docs.append(Document(page_content=text,
                                     metadata={"source": path.name, "page": None}))
    return docs


def split_documents(docs: List[Document], chunk_size: int, chunk_overlap: int) -> List[Document]:
    """Cut documents into overlapping chunks; metadata is kept on every chunk."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(docs)
    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk"] = index
    return chunks


def chunk_id(chunk: Document) -> str:
    """Stable id, so ingesting the same file twice does not create duplicates."""
    key = f'{chunk.metadata.get("source")}|{chunk.metadata.get("page")}|{chunk.page_content}'
    return hashlib.sha1(key.encode("utf-8")).hexdigest()


# --------------------------------------------------------- vector store

def get_vectorstore(settings: Settings):
    """Chroma collection with local Hugging Face embeddings (no API key needed)."""
    from langchain_chroma import Chroma
    from langchain_community.embeddings.fastembed import FastEmbedEmbeddings

    embeddings = FastEmbedEmbeddings(model_name=settings.embed_model)
    return Chroma(collection_name=settings.collection,
                  embedding_function=embeddings,
                  persist_directory=settings.db_dir)


def reset_store(settings: Settings) -> None:
    shutil.rmtree(settings.db_dir, ignore_errors=True)


def retrieve(store, question: str, k: int) -> List[Tuple[Document, float]]:
    """Return the k most similar chunks with their distance (lower = closer)."""
    return store.similarity_search_with_score(question, k=k)


# ------------------------------------------------------------- prompting

SYSTEM_PROMPT = (
    "You answer questions using ONLY the numbered sources provided. "
    "Cite the sources you use like [1] or [2]. "
    "If the answer is not contained in the sources, say clearly that you "
    "cannot find it in the documents. "
    "Answer in the same language as the question."
)


def format_source(doc: Document) -> str:
    page = doc.metadata.get("page")
    return f'{doc.metadata.get("source")}' + (f", S. {page}" if page else "")


def build_prompt(question: str, docs: List[Document]) -> str:
    parts = []
    for number, doc in enumerate(docs, start=1):
        parts.append(f"[{number}] ({format_source(doc)})\n{doc.page_content.strip()}")
    sources = "\n\n".join(parts)
    return f"Sources:\n\n{sources}\n\nQuestion: {question}"


# ------------------------------------------------------- tokens + costs

def estimate_tokens(text: str) -> int:
    """Rough estimate (about 4 characters per token) for dry runs."""
    return max(1, len(text) // 4)


def calc_cost(tokens_in: int, tokens_out: int,
              price_in: Optional[float], price_out: Optional[float]) -> Optional[float]:
    """Cost in USD, or None if no prices are configured."""
    if price_in is None or price_out is None:
        return None
    return tokens_in / 1_000_000 * price_in + tokens_out / 1_000_000 * price_out


# ---------------------------------------------------------------- answer

@dataclass
class Answer:
    text: str
    sources: List[str] = field(default_factory=list)
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: Optional[float] = None
    estimated: bool = False


def answer_question(question: str, settings: Settings, store=None,
                    dry_run: bool = False, k: Optional[int] = None) -> Answer:
    store = store or get_vectorstore(settings)
    hits = retrieve(store, question, k or settings.top_k)
    docs = [doc for doc, _score in hits]
    sources = [format_source(d) for d in docs]
    if not docs:
        return Answer(text="No documents in the index yet. Run ingest.py first.")

    prompt = build_prompt(question, docs)

    if dry_run:
        tokens_in = estimate_tokens(SYSTEM_PROMPT + prompt)
        return Answer(text="(dry run: no LLM call)\n\n" + prompt, sources=sources,
                      tokens_in=tokens_in, tokens_out=0,
                      cost_usd=calc_cost(tokens_in, 0, settings.price_in, settings.price_out),
                      estimated=True)

    import anthropic

    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
    response = client.messages.create(
        model=settings.llm_model,
        max_tokens=settings.max_answer_tokens,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
    )
    text = "".join(block.text for block in response.content if block.type == "text")
    tokens_in, tokens_out = response.usage.input_tokens, response.usage.output_tokens
    return Answer(text=text, sources=sources, tokens_in=tokens_in, tokens_out=tokens_out,
                  cost_usd=calc_cost(tokens_in, tokens_out, settings.price_in, settings.price_out))
