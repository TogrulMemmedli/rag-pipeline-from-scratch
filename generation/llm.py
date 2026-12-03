
import requests


OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen2.5:3b-instruct"


def build_rag_prompt(context, query):

    return f"""
        Answer the question using only the provided context.
        If the context does not contain the answer, say that you do not know.
        Be concise and answer directly.

        Context:
        {context}

        Question:
        {query}

        Answer:
        """.strip()


def build_general_prompt(query):

    return f"""
        Question:
        {query}

        Answer:
        """.strip()


def generate_response(prompt):

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL_NAME,
            "prompt": prompt,
            "stream": False
        },
        timeout=300
    )

    response.raise_for_status()

    return response.json()["response"].strip()
