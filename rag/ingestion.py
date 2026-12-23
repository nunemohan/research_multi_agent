
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

from config.settings import settings


def load_documents():

    documents = []
    document_path = Path(settings.DOCUMENT_PATH)

    for file_path in document_path.glob("*.txt"):

        content = file_path.read_text(encoding="utf-8")

        if not content.strip():
            continue

        documents.append(
            Document(
                page_content=content,
                metadata={
                    "source": file_path.name
                }
            )
        )

    if not documents:
        raise ValueError("No documents found in documents folder")

    print(f"Loaded {len(documents)} documents")

    return documents


def split_documents(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunks = splitter.split_documents(documents)

    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = index

    print(f"Generated {len(chunks)} chunks")

    return chunks


def create_embeddings():

    return OpenAIEmbeddings(
        model=settings.EMBEDDING_MODEL,
        api_key=settings.OPENAI_API_KEY
    )


def build_vector_store():

    documents = load_documents()

    chunks = split_documents(documents)

    embeddings = create_embeddings()

    vector_store = FAISS.from_documents(
        chunks,
        embeddings
    )

    vector_store.save_local(
        settings.VECTOR_STORE_PATH
    )

    print("FAISS vector store created successfully")

    return vector_store


if __name__ == "__main__":
    build_vector_store()
