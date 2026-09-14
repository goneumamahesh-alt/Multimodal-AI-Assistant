from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

DB_PATH = "chroma_db"


def get_retriever():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vector_store = Chroma(
        persist_directory=DB_PATH,
        embedding_function=embeddings
    )

    retriever = vector_store.as_retriever(
        search_kwargs={"k": 3}
    )

    return retriever


if __name__ == "__main__":
    retriever = get_retriever()

    question = "What is inheritance in Java?"

    results = retriever.invoke(question)

    print("Question:", question)
    print("\nRelevant chunks:\n")

    for i, doc in enumerate(results):
        print(f"--- Result {i + 1} ---")
        print(doc.page_content)
        print()