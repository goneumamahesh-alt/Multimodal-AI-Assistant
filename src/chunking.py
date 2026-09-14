from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.document_loader import load_pdf


file_path = "data/documents/core_java_interview_qa.pdf"

documents = load_pdf(file_path)

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = text_splitter.split_documents(documents)

print("Total pages:", len(documents))
print("Total chunks:", len(chunks))

for i, chunk in enumerate(chunks[:5]):
    print(f"\n--- Chunk {i + 1} ---")
    print(chunk.page_content)