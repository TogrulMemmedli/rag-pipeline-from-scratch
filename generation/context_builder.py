
def build_context(results):

    if not results:
        return ""

    context_parts = []

    for index, result in enumerate(results, start=1):

        context_parts.append(
            f"[Source {index}]\n{result['text']}"
        )

    return "\n\n".join(context_parts)


if __name__ == "__main__":

    from retrieval.semantic_search import semantic_search

    query = "Why was Alice feeling tired?"

    results = semantic_search(
        query,
        candidate_k=50,
        final_k=5
    )

    context = build_context(results)

    print("\n========== GENERATED CONTEXT ==========")
    print(context)
