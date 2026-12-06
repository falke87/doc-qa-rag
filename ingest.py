"""Index a folder of documents:  python ingest.py examples/  [--reset]"""

import argparse

from rag_core import (Settings, chunk_id, get_vectorstore, load_documents,
                      reset_store, split_documents)


def main() -> None:
    parser = argparse.ArgumentParser(description="Add documents to the vector store.")
    parser.add_argument("folder", help="folder with .pdf, .txt or .md files")
    parser.add_argument("--reset", action="store_true", help="delete the existing index first")
    args = parser.parse_args()

    settings = Settings()
    if args.reset:
        reset_store(settings)

    docs = load_documents(args.folder)
    if not docs:
        print(f"No supported files found in {args.folder}")
        return
    chunks = split_documents(docs, settings.chunk_size, settings.chunk_overlap)

    store = get_vectorstore(settings)
    store.add_documents(chunks, ids=[chunk_id(c) for c in chunks])

    files = sorted({d.metadata["source"] for d in docs})
    print(f"Indexed {len(files)} file(s), {len(docs)} page(s)/text(s), {len(chunks)} chunk(s).")
    for name in files:
        print(f"  - {name}")


if __name__ == "__main__":
    main()
