import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq

from src.retrieval import get_retriever


load_dotenv()


def create_rag_chain():

    retriever = get_retriever()

    llm = ChatGroq(
        model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"),
        temperature=0,
    )
    

    return retriever, llm


def ask_question(question):

    retriever, llm = create_rag_chain()

    # Retrieve relevant chunks
    documents = retriever.invoke(question)

    context = "\n\n".join(
        document.page_content
        for document in documents
    )

    prompt = f"""
You are a helpful Core Java assistant.

Answer the user's question using ONLY the context provided below.

If the answer is not available in the context,
say "I don't know based on the provided document."

Context:
{context}

Question:
{question}

Answer:
"""

    response = llm.invoke(prompt)

    return response.content


if __name__ == "__main__":

    question = "What is inheritance in Java?"

    answer = ask_question(question)

    print("\nQuestion:")
    print(question)

    print("\nAnswer:")
    print(answer)