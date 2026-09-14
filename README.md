# ☕ JavaMind AI – Core Java RAG Chatbot

JavaMind AI is an AI-powered chatbot that answers Core Java questions using a custom PDF knowledge base.

The project uses Retrieval-Augmented Generation (RAG) to retrieve relevant information from the Core Java PDF and generate accurate answers using an LLM.

## 🚀 Features

- 📄 Load and process Core Java PDF documents
- ✂️ Split documents into smaller text chunks
- 🧠 Generate embeddings using HuggingFace
- 🗄️ Store embeddings in ChromaDB
- 🔍 Retrieve relevant document chunks
- 🤖 Generate answers using Groq LLM
- 💬 Interactive Streamlit chatbot UI
- 🛡️ Responds with "I don't know based on the provided document" when relevant information is unavailable

## 🛠️ Technologies Used

- Python
- LangChain
- HuggingFace Embeddings
- ChromaDB
- Groq LLM
- Streamlit
- PyPDF

## 🏗️ Project Architecture

PDF Document
     ↓
Document Loader
     ↓
Text Chunking
     ↓
HuggingFace Embeddings
     ↓
ChromaDB
     ↓
Retriever
     ↓
Relevant Context
     ↓
Groq LLM
     ↓
Final Answer
     ↓
Streamlit Chatbot

## 📁 Project Structure

rag_chatbot/
│
├── data/
│   └── documents/
│       └── core_java_interview_qa.pdf
│
├── src/
│   ├── document_loader.py
│   ├── chunking.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── retrieval.py
│   └── rag_chain.py
│
├── chroma_db/
├── app.py
├── .env
└── README.md

## ⚙️ Installation

Clone the repository:

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd javamind-ai-rag-chatbot