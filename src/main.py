import rag


def main():
    print("Building the index...")
    chunks, chunk_vectors = rag.build_index()  # done once, reused for every question
    print(f"Ready: {len(chunks)} chunks. Type a question, or press Enter to quit.\n")

    while True:
        question = input("Question: ").strip()
        if not question:
            break

        reply, hits = rag.answer(question, chunks, chunk_vectors, k=3)

        print(f"\n{reply}\n")
        print("Sources:")
        for score, chunk in hits:
            print(f"  {score:.3f}  {chunk.strip().splitlines()[0]}")
        print()


if __name__ == "__main__":
    main()
