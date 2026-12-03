from elasticsearch.helpers import bulk

from vectordb.elasticsearch_config import client


INDEX_NAME = "alice_rag"


def upload_to_elasticsearch(chunks, embeddings):

    if len(chunks) != len(embeddings):
        raise ValueError(
            "Chunks and embeddings count do not match!"
        )

    if not chunks:
        raise ValueError("No chunks provided for upload!")

    if not client.indices.exists(index=INDEX_NAME):
        raise ValueError(
            f"Index '{INDEX_NAME}' does not exist!"
        )

    actions = (
        {
            "_index": INDEX_NAME,
            "_id": chunk_id,
            "_source": {
                "chunk_id": chunk_id,
                "text": chunk,
                "embedding": embedding.tolist()
            }
        }
        for chunk_id, (chunk, embedding)
        in enumerate(zip(chunks, embeddings))
    )

    success, errors = bulk(
        client,
        actions,
        raise_on_error=False
    )

    print("\n========== ELASTICSEARCH UPLOAD ==========")
    print("Expected documents:", len(chunks))
    print("Successfully uploaded:", success)
    print("Failed documents:", len(errors))

    if errors:

        print("\n========== UPLOAD ERRORS ==========")

        for error in errors[:5]:
            print(error)

        raise RuntimeError(
            f"Failed to upload {len(errors)} documents!"
        )

    client.indices.refresh(index=INDEX_NAME)

    actual_count = client.count(
        index=INDEX_NAME
    )["count"]

    print("Documents currently in index:", actual_count)

    if actual_count < success:
        raise RuntimeError(
            "Elasticsearch document count verification failed!"
        )

    return success, errors