
from retrieval.semantic_search import semantic_search


RERANKING_THRESHOLD = -1.0

CANDIDATE_K = 50
FINAL_K = 5


def route_query(query):

    results = semantic_search(
        query,
        candidate_k=CANDIDATE_K,
        final_k=FINAL_K
    )

    if not results:
        return {
            "route": "GENERAL",
            "results": []
        }

    best_score = results[0]["reranking_score"]

    if best_score >= RERANKING_THRESHOLD:
        return {
            "route": "RAG",
            "results": results
        }

    return {
        "route": "GENERAL",
        "results": []
    }


if __name__ == "__main__":

    test_queries = [
        "Why was Alice tired?",
        "Who did Alice meet?",
        "What happened in Wonderland?",
        "Hello, how are you?",
        "Explain neural networks.",
        "What is the capital of Japan?"
    ]

    print("\n========== QUERY ROUTING TEST ==========")

    for query in test_queries:

        routing_result = route_query(query)

        print(f"\nQuery: {query}")
        print("Route:", routing_result["route"])

        if routing_result["results"]:
            best_score = routing_result["results"][0]["reranking_score"]
            print("Best reranking score:", best_score)
