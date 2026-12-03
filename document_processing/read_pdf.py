
import pymupdf


def read_pdf(file_path, start_page=1, end_page=None):

    with pymupdf.open(file_path) as pdf:

        total_pages = len(pdf)

        if end_page is None:
            end_page = total_pages

        if (
            start_page < 1
            or end_page > total_pages
            or start_page > end_page
        ):
            raise ValueError("Invalid page range!")

        pages_text = []

        for page_number in range(start_page - 1, end_page):

            page_text = pdf[page_number].get_text().strip()

            pages_text.append(page_text)

        full_text = "\n".join(pages_text)

    return full_text
