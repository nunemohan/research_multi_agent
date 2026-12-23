import os

from dotenv import load_dotenv

load_dotenv()


class Settings:

    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

    CHAT_MODEL = os.getenv(
        "OPENAI_MODEL",
        "gpt-4o-mini"
    )

    EMBEDDING_MODEL = os.getenv(
        "EMBEDDING_MODEL",
        "text-embedding-3-small"
    )

    VECTOR_STORE_PATH = "faiss_index"

    DOCUMENT_PATH = "documents"


settings = Settings()