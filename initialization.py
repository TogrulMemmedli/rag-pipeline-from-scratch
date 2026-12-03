from vectordb.elasticsearch_config import client
from vectordb.elasticsearch_create_index import (
    create_index,
)
from vectordb.elasticsearch_upload import (
    upload_to_elasticsearch,
)

from document_processing.preprocessing import preprocess_pdf
from document_processing.chunking import create_chunks
from retrieval.embedding import model, generate_embeddings


INDEX_NAME = "alice_rag"
PDF_PATH = "./data/example.pdf"


def initialize_system():

    print("\n========== SYSTEM INITIALIZATION ==========")

    # 1. Check Elasticsearch connection
    if not client.ping():
        raise ConnectionError("Elasticsearch connection failed!")

    print("Elasticsearch connection successful.")

    # 2. Check whether index exists
    if client.indices.exists(index=INDEX_NAME):
        print(f"Index '{INDEX_NAME}' already exists.")
        print("Skipping document ingestion.")
        return

    # 3. Create Elasticsearch index
    create_index()

    # 4. Extract and preprocess document
    print("\nProcessing document...")

    text = preprocess_pdf(PDF_PATH)

    # 5. Create chunks
    print("\nCreating chunks...")

    tokenizer = model.tokenizer

    chunks = create_chunks(text, tokenizer)

    print("Total chunks:", len(chunks))


    # 6. Generate embeddings
    print("\nGenerating embeddings...")

    embeddings = generate_embeddings(chunks)

    print("Total embeddings:", len(embeddings))


    # 7. Upload data to Elasticsearch
    print("\nUploading data...")

    success, errors = upload_to_elasticsearch(
        chunks,
        embeddings
    )

    if errors:
        raise RuntimeError(
            f"Upload completed with {len(errors)} errors!"
        )

    print("Successfully uploaded:", success)


if __name__ == "__main__":
    initialize_system()