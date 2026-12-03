
from vectordb.elasticsearch_config import client
from retrieval.embedding import model
from retrieval.reranking import rerank_chunks


INDEX_NAME = "alice_rag"


def semantic_search(query, candidate_k=50, final_k=5):

    query_embedding = model.encode(query).tolist()

    response = client.search(
        index=INDEX_NAME,
        knn={
            "field": "embedding",
            "query_vector": query_embedding,
            "k": candidate_k,
            "num_candidates": 100
        }
    )

    hits = response["hits"]["hits"]

    if not hits:
        return []

    ranked_results = rerank_chunks(
        query,
        hits,
        top_k=final_k
    )

    return ranked_results


if __name__ == "__main__":

    sentence_1 = "Why was Alice feeling tired?"
    sentence_2 = "What made Alice feel exhausted?"

    embedding_1 = model.encode(sentence_1)
    embedding_2 = model.encode(sentence_2)

    similarity = model.similarity(
        embedding_1,
        embedding_2
    )

    print("Semantic similarity:", similarity.item())
