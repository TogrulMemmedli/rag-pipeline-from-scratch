
from nltk.tokenize import sent_tokenize
from transformers import AutoTokenizer
from document_processing.preprocessing import preprocess_pdf
import numpy as np


def analyze_sentences(text, tokenizer):

    sentences = sent_tokenize(text)

    sentence_data = []

    for index, sentence in enumerate(sentences):

        token_count = len(
            tokenizer(
                sentence,
                add_special_tokens=False
            )["input_ids"]
        )

        sentence_data.append({
            "sentence_id": index + 1,
            "text": sentence,
            "tokens": token_count
        })

    token_counts = [
        item["tokens"] for item in sentence_data
    ]

    print("\n========== SENTENCE ANALYSIS ==========")

    print("Total sentences:", len(sentences))
    print("Total tokens:", sum(token_counts))
    print("Average tokens:", round(np.mean(token_counts), 2))
    print("Median tokens:", round(np.median(token_counts), 2))
    print("Standard deviation:", round(np.std(token_counts), 2))

    print("Minimum tokens:", min(token_counts))
    print("Maximum tokens:", max(token_counts))

    print("\n========== PERCENTILES ==========")

    for percentile in [25, 50, 75, 90, 95]:
        value = np.percentile(token_counts, percentile)
        print(f"{percentile}th percentile: {value:.2f}")

    print("\n========== 10 SHORTEST SENTENCES ==========")

    shortest = sorted(
        sentence_data,
        key=lambda item: item["tokens"]
    )[:10]

    for item in shortest:
        print(
            f"\nSentence {item['sentence_id']} "
            f"({item['tokens']} tokens):"
        )
        print(item["text"])

    print("\n========== 10 LONGEST SENTENCES ==========")

    longest = sorted(
        sentence_data,
        key=lambda item: item["tokens"],
        reverse=True
    )[:10]

    for item in longest:
        print(
            f"\nSentence {item['sentence_id']} "
            f"({item['tokens']} tokens):"
        )
        print(item["text"])

    return sentence_data


if __name__ == "__main__":

    tokenizer = AutoTokenizer.from_pretrained(
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    text = preprocess_pdf(
        "example.pdf",
        start_page=9,
        end_page=102
    )

    sentence_data = analyze_sentences(text, tokenizer)
