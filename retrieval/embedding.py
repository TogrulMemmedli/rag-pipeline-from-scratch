
from sentence_transformers import SentenceTransformer

from document_processing.preprocessing import preprocess_pdf
from document_processing.chunking import create_chunks


model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def generate_embeddings(chunks, verbose=True):

    if verbose:
        print("\n========== EMBEDDING GENERATION ==========")
        print("Total chunks received:", len(chunks))

    embeddings = model.encode(
        chunks,
        show_progress_bar=verbose
    )

    if verbose:
        print("\n========== EMBEDDING RESULTS ==========")
        print("Total embeddings:", len(embeddings))
        print("Embedding matrix shape:", embeddings.shape)
        print("Data type:", embeddings.dtype)

        for i, embedding in enumerate(embeddings[:3]):
            print(f"\n--- Embedding {i + 1} ---")
            print("Dimensions:", embedding.shape)
            print("First 5 values:", embedding[:5])

    return embeddings


if __name__ == "__main__":

    print("\n========== 1. PDF PREPROCESSING ==========")

    cleaned_text = preprocess_pdf("example.pdf", start_page=9, end_page=102)

    print("Preprocessed text length:", len(cleaned_text))
    print("First 300 characters:")
    print(cleaned_text[:300])

    print("\n========== 2. CHUNKING ==========")

    chunks = create_chunks(
        cleaned_text,
        model.tokenizer,
        max_size=210
    )

    print("Total chunks:", len(chunks))

    for i, chunk in enumerate(chunks[:3]):
        print(f"\n--- Chunk {i + 1} ---")
        print("Text:", chunk)

    print("\n========== 3. EMBEDDING ==========")

    embeddings = generate_embeddings(chunks)

