from rag_app.rag.pipeline import run_rag


def main():
    print("YouTube Transcript RAG Application (type 'exit' to quit)")
    while True:
        question = input("\nYou: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue

        try:
            result = run_rag(question)
            print(f"\nStrategy: {result['strategy']}")
            print(f"\nAnswer:\n{result['answer']}")
        except Exception as error:
            print(f"\nError: {type(error).__name__}: {error}")


if __name__ == "__main__":
    main()