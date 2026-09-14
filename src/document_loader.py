from langchain_community.document_loaders import PyPDFLoader


def load_pdf(file_path):
    loader = PyPDFLoader(file_path)
    documents = loader.load()
    return documents


if __name__ == "__main__":
    file_path = "data/documents/core_java_interview_qa.pdf"

    documents = load_pdf(file_path)

    print("Number of pages:", len(documents))

    for i, doc in enumerate(documents[:2]):
        print(f"\n--- Page {i + 1} ---")
        print(doc.page_content[:1000])