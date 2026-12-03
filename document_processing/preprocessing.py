
import re
from document_processing.read_pdf import read_pdf


def preprocess_pdf(file_path, start_page=1, end_page=None):

    text = read_pdf(file_path, start_page, end_page)

    cleaned_text = re.sub(r"(\w+)-\n(\w+)", r"\1\2", text)

    cleaned_text = re.sub(r"(?m)^[ \t]*\d+[ \t]*$", "", cleaned_text)

    cleaned_text = re.sub(r"(?<!\n)\n(?!\n)", " ", cleaned_text)

    cleaned_text = re.sub(r"[ \t]+", " ", cleaned_text)

    cleaned_text = re.sub(r"\n{3,}", "\n\n", cleaned_text)

    cleaned_text = re.sub(r"\s+", " ", cleaned_text)

    if not cleaned_text.strip():
        raise ValueError("Extracted text is empty!")

    cleaned_text = cleaned_text.strip()

    return cleaned_text


if __name__ == "__main__":

    cleaned_text = preprocess_pdf(
        "example.pdf",
        start_page=9,
        end_page=102
    )

    print("Preprocessed text length:", len(cleaned_text))
    print(cleaned_text[:3000])
