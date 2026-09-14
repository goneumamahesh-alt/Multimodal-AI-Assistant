from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from src.document_loader import load_pdf
from langchain_text_splitters import RecursiveCharacterTextSplitter


PDF_PATH = "data/documents/core_java_interview_qa.pdf"
DB_PATH = "chroma_db"


def create_vector_store():

    # 1. Load PDF
    documents = load_pdf(PDF_PATH)

    # 2. Split into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = text_splitter.split_documents(documents)

    print("Total chunks:", len(chunks))

    # 3. Create embedding model
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # 4. Store chunks + embeddings in ChromaDB
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=DB_PATH
    )

    print("Vector database created successfully!")

    return vector_store


if __name__ == "__main__":
    create_vector_store()