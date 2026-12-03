from initialization import initialize_system

from routing.query_routing import route_query
from generation.context_builder import build_context
from generation.llm import (
    build_rag_prompt,
    build_general_prompt,
    generate_response
)


def main():

    initialize_system()

    print("\n========== MINI RAG SYSTEM ==========")
    print("Ask a question (type 'exit' to quit).")

    while True:

        query = input("\nYou: ").strip()

        if query.lower() == "exit":
            print("Exiting RAG system...")
            break

        if not query:
            continue

        print("\nAnalyzing query...")

        routing_result = route_query(query)

        route = routing_result["route"]
        results = routing_result["results"]

        print("Selected route:", route)

        if route == "RAG":

            context = build_context(results)
            prompt = build_rag_prompt(context, query)

        else:

            prompt = build_general_prompt(query)

        print("\nGenerating answer...")

        answer = generate_response(prompt)

        print("\nAssistant:", answer)


if __name__ == "__main__":
    main()