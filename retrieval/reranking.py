
from sentence_transformers import CrossEncoder

model = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)



def rerank_chunks(query, hits, top_k=5):
    chunks = [
        hit["_source"]["text"]
        for hit in hits
    ]

    pairs = [
        (query, chunk)
        for chunk in chunks
    ]

    scores = model.predict(pairs)

    ranked_results = []

    for hit, score in zip(hits, scores):
        ranked_results.append({
            "chunk_id": hit["_source"]["chunk_id"],
            "text": hit["_source"]["text"],
            "retrieval_score": hit["_score"],
            "reranking_score": float(score)
        })

    ranked_results.sort(
        key=lambda item: item["reranking_score"],
        reverse=True
    )

    return ranked_results[:top_k]
