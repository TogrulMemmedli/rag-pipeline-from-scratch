
from nltk.tokenize import sent_tokenize


def split_long_sentence(sentence, tokenizer, max_size):
    token_ids = tokenizer(
        sentence,
        add_special_tokens=False
    )["input_ids"]

    parts = []

    for start in range(0, len(token_ids), max_size):

        part_ids = token_ids[start:start + max_size]

        part = tokenizer.decode(
            part_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        )

        parts.append(part)

    return parts


def create_chunks(text, tokenizer, max_size=210):

    sentences = sent_tokenize(text)

    special_tokens = tokenizer.num_special_tokens_to_add(
        pair=False
    )

    content_limit = max_size - special_tokens

    if content_limit <= 0:
        raise ValueError("Invalid maximum token size.")

    chunks = []
    current_chunk = []
    current_token_count = 0

    for sentence in sentences:

        sentence_token_count = len(
            tokenizer(
                sentence,
                add_special_tokens=False
            )["input_ids"]
        )

        # Flush the current normal chunk before processing
        # an exceptionally long sentence.
        if sentence_token_count > content_limit:

            if current_chunk:
                chunks.append(" ".join(current_chunk))
                current_chunk = []
                current_token_count = 0

            long_sentence_parts = split_long_sentence(
                sentence,
                tokenizer,
                content_limit
            )

            chunks.extend(long_sentence_parts)

            continue

        # Check whether the sentence fits into the current chunk.
        proposed_size = current_token_count + sentence_token_count

        if proposed_size <= content_limit:

            current_chunk.append(sentence)
            current_token_count = proposed_size

        else:

            chunks.append(" ".join(current_chunk))

            current_chunk = [sentence]
            current_token_count = sentence_token_count

    # Add the remaining sentences.
    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks


if __name__ == "__main__":

    from transformers import AutoTokenizer
    from document_processing.preprocessing import preprocess_pdf

    tokenizer = AutoTokenizer.from_pretrained(
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    text = preprocess_pdf(
        "example.pdf",
        start_page=9,
        end_page=102
    )

    chunks = create_chunks(text, tokenizer)

    chunk_sizes = [
        len(
            tokenizer(
                chunk,
                add_special_tokens=False
            )["input_ids"]
        )
        for chunk in chunks
    ]
    special_tokens = tokenizer.num_special_tokens_to_add(pair=False)


    print("\n========== CHUNKING RESULTS ==========")
    print("Total chunks:", len(chunks))
    print("Average tokens:", round(sum(chunk_sizes) / len(chunk_sizes), 2))
    print("Minimum tokens:", min(chunk_sizes))
    print("Maximum tokens:", max(chunk_sizes))

    print("Chunks exceeding limit:", sum(
        size + special_tokens > 210 for size in chunk_sizes
    ))

    print("\n========== FIRST 3 CHUNKS ==========")

    for i, chunk in enumerate(chunks[:3]):
        print(f"\n--- Chunk {i + 1} ({chunk_sizes[i]} tokens) ---")
        print(chunk)
