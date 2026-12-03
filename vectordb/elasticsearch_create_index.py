from vectordb.elasticsearch_config import client


INDEX_NAME = "alice_rag"


def create_index():

    if client.indices.exists(index=INDEX_NAME):
        print(f"Index '{INDEX_NAME}' already exists.")
        return False

    client.indices.create(
        index=INDEX_NAME,
        settings={
            "number_of_shards": 1,
            "number_of_replicas": 0
        },
        mappings={
            "properties": {
                "chunk_id": {
                    "type": "integer"
                },
                "text": {
                    "type": "text"
                },
                "embedding": {
                    "type": "dense_vector",
                    "dims": 384,
                    "index": True,
                    "similarity": "cosine"
                }
            }
        }
    )

    print(f"Index '{INDEX_NAME}' created successfully!")
    return True


if __name__ == "__main__":
    create_index()