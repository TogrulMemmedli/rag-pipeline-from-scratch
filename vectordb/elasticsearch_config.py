
import os

from dotenv import load_dotenv
from elasticsearch import Elasticsearch


load_dotenv()

ELASTICSEARCH_URL = os.getenv("ELASTICSEARCH_URL")
ELASTICSEARCH_USERNAME = os.getenv("ELASTICSEARCH_USERNAME")
ELASTICSEARCH_PASSWORD = os.getenv("ELASTICSEARCH_PASSWORD")


if not all([
    ELASTICSEARCH_URL,
    ELASTICSEARCH_USERNAME,
    ELASTICSEARCH_PASSWORD
]):
    raise ValueError("Elasticsearch configuration is incomplete!")


client = Elasticsearch(
    ELASTICSEARCH_URL,
    basic_auth=(
        ELASTICSEARCH_USERNAME,
        ELASTICSEARCH_PASSWORD
    )
)


if client.ping():
    print("Successfully connected to Elasticsearch!")
else:
    raise ConnectionError("Elasticsearch connection failed!")
