"""Ask questions about the indexed documents.

    python ask.py "Wie hoch ist die Hotelpauschale?"
    python ask.py                      # interactive mode
    python ask.py "..." --dry-run      # show retrieved sources, no LLM call
"""

import argparse

from rag_core import Settings, answer_question, get_vectorstore


def show(answer) -> None:
    print("\n" + answer.text.strip() + "\n")
    print("Sources:")
    for number, source in enumerate(answer.sources, start=1):
        print(f"  [{number}] {source}")
    label = "estimated" if answer.estimated else "measured"
    cost = f"{answer.cost_usd:.5f} USD" if answer.cost_usd is not None else "n/a (set prices in .env)"
    print(f"Tokens ({label}): in={answer.tokens_in}, out={answer.tokens_out}  |  cost: {cost}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask questions about your documents.")
    parser.add_argument("question", nargs="?", help="question (omit for interactive mode)")
    parser.add_argument("--k", type=int, help="number of chunks to retrieve")
    parser.add_argument("--dry-run", action="store_true", help="retrieve only, no LLM call")
    args = parser.parse_args()

    settings = Settings()
    store = get_vectorstore(settings)

    if args.question:
        show(answer_question(args.question, settings, store, args.dry_run, args.k))
        return

    print("Interactive mode. Empty line to quit.")
    while True:
        question = input("> ").strip()
        if not question:
            break
        show(answer_question(question, settings, store, args.dry_run, args.k))


if __name__ == "__main__":
    main()
