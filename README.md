# doc-qa-rag

A small **Retrieval-Augmented Generation (RAG)** tool: ask questions in natural
language about your own documents (PDF, TXT, Markdown) and get answers **with
source citations** and a **token and cost report** for every question.

Built as a personal project to explore how a RAG pipeline can be kept small,
transparent and cheap to run.

```
Ingest:  documents ──► split into chunks ──► local embeddings ──► Chroma (vector DB)

Ask:     question ──► embed ──► top-k similar chunks ──► prompt with numbered sources
                                                          │
                                                          ▼
                              answer + citations [1][2] + tokens + cost  ◄── Claude API
```

## Features

- Loads PDF (page by page, so citations include the page number), TXT and MD files
- Chunking with overlap (LangChain `RecursiveCharacterTextSplitter`)
- **Local multilingual embeddings** from Hugging Face via `fastembed` – no API key, works for German and English
- **Chroma** as persistent local vector database; re-ingesting the same file does not create duplicates
- Answers only from the retrieved sources, cites them, and says so when the answer is not in the documents
- **Token usage and cost** per question (measured from the API response; prices are configurable)
- `--dry-run` mode: shows which chunks would be sent and an estimated token count, without calling the LLM
- Unit tests that run offline (fake vector store and fake API client), CI with GitHub Actions, Dockerfile

## Quick start (Windows / macOS / Linux)

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

copy .env.example .env          # macOS/Linux: cp .env.example .env
# then put your ANTHROPIC_API_KEY (and optionally current prices) into .env

python ingest.py examples/ --reset
python ask.py "Wie viel wird für ein Hotel in Paris pro Nacht erstattet?"
python ask.py                   # interactive mode
```

The first run downloads the embedding model (a few hundred MB) once.

Example output (illustrative, numbers depend on model and prices):

```
In Paris liegt die Obergrenze bei 190 Euro pro Nacht [1].

Sources:
  [1] reisekostenrichtlinie.md
  [2] reisekostenrichtlinie.md
Tokens (measured): in=412, out=24  |  cost: 0.00053 USD
```

The two documents in `examples/` are fictional test data.

## Configuration (`.env`)

| Variable | Default | Meaning |
|---|---|---|
| `LLM_MODEL` | `claude-haiku-5-5` | model used to write the answer |
| `EMBED_MODEL` | `paraphrase-multilingual-MiniLM-L12-v2` | local embedding model |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 800 / 100 | characters per chunk / overlap |
| `TOP_K` | 4 | chunks sent to the model per question |
| `PRICE_INPUT_PER_MTOK` / `PRICE_OUTPUT_PER_MTOK` | empty | USD per 1M tokens, for the cost report |

## Design decisions

- **Local embeddings instead of an embedding API**: indexing costs nothing, and
  document text only leaves the machine for the few chunks that are sent with a question.
- **Anthropic SDK called directly** instead of through a LangChain chain: the exact
  token usage from the API response is shown for every question, which makes cost
  control easy to explain and to check.
- **Small `TOP_K` and a cheap model** by default: for most questions 3–4 relevant
  chunks are enough, which keeps each question at a fraction of a cent.
- **Prices are configuration, not code**, because they change.

## Tests

```bash
pytest -q
```

## Limitations and next steps

- Pure vector search; next: hybrid search (keyword + vector) and re-ranking
- A small evaluation set (questions with expected answers) to measure answer quality
- Web interface, and support for further LLM providers or a locally hosted model
- Scanned PDFs without a text layer would need OCR

## License

MIT – see [LICENSE](LICENSE).
