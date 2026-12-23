
from pathlib import Path

from langchain_community.vectorstores import FAISS

from rag.ingestion import (
    create_embeddings,
    build_vector_store
)

from config.settings import settings


def get_vector_store():

    index_path = Path(settings.VECTOR_STORE_PATH)

    if not index_path.exists():

        print("FAISS index not found. Creating new index...")

        return build_vector_store()

    embeddings = create_embeddings()

    vector_store = FAISS.load_local(
        str(index_path),
        embeddings,
        allow_dangerous_deserialization=True
    )

    print("FAISS vector store loaded")

    return vector_store


def retrieve_documents(question: str, k: int = 3):

    vector_store = get_vector_store()

    results = vector_store.similarity_search_with_score(
        question,
        k=k
    )

    retrieved_documents = []

    for document, score in results:

        retrieved_documents.append({
            "content": document.page_content,
            "source": document.metadata["source"],
            "chunk_id": document.metadata["chunk_id"],
            "score": float(score)
        })

    return retrieved_documents


if __name__ == "__main__":

    question = "What are the security risks in enterprise GenAI?"

    results = retrieve_documents(question)

    for result in results:

        print("\nSource:", result["source"])
        print("Chunk:", result["chunk_id"])
        print("Distance:", result["score"])
        print("Content:", result["content"])
