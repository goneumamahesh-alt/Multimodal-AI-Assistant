# 🧠 Multimodal AI Assistant
### AI-Powered Document & Media Intelligence Platform

> **"One AI. Every Format. Infinite Possibilities."**

Multimodal AI Assistant is a modular SaaS RAG and Media Intelligence platform built with Python, Streamlit, LangChain, ChromaDB, Groq, HuggingFace, RapidOCR, and OpenCV. It processes **Text, PDFs, Images, Audio, and Video** into searchable knowledge with verifiable citations, page references, and timestamps.

---

## ✨ Key Capabilities

- **💬 Multimodal AI Chat**: Context-aware follow-up conversations and RAG question answering across indexed PDFs, images, audio transcripts, and video analyses, with inline media upload, media-type filters, and expandable **View Sources** citations.
- **📚 PDF Intelligence (`PyPDF` + `LangChain` + `ChromaDB`)**: Multi-PDF upload, SHA-256 duplicate detection, 500-character recursive chunking, `all-MiniLM-L6-v2` embeddings, semantic chunk search with relevance scores, and one-click document summarization.
- **🖼️ Image Analysis (`BLIP` + `RapidOCR` + `Groq`)**: Supports JPG, JPEG, PNG, and WEBP for visual captioning, OCR text extraction, chart/diagram/screenshot analysis, and Q&A indexed into ChromaDB.
- **🎙️ Audio Analysis (`Groq Whisper`)**: Supports WAV, MP3, and M4A speech-to-text via `whisper-large-v3-turbo` with segment timestamps (`[MM:SS - MM:SS]`), key-point summarization, and timestamped RAG Q&A.
- **🎬 Video Analysis (`OpenCV` + `imageio-ffmpeg` + `Whisper` + `BLIP/OCR`)**: Extracts evenly spaced representative MP4 frames with timestamps plus the audio track, combines visual frame analysis with speech transcription, and clearly reports sampled frame coverage.
- **📊 Dashboard, Chat History & Settings**: Live workspace metrics, session conversation browser, configurable `top-k` retrieval, file size validation, and secure `.env` configuration.

---

## 🛠️ Technology Stack

- **UI Framework:** Streamlit (Light SaaS design system in `src/ui/`)
- **Text / RAG LLM:** Groq (`openai/gpt-oss-20b` via `langchain-groq`)
- **Audio Transcription:** Groq Whisper (`whisper-large-v3-turbo`)
- **Image Captioning & OCR:** HuggingFace `Salesforce/blip-image-captioning-base` + `rapidocr-onnxruntime`
- **Video Processing:** `opencv-python` + `imageio-ffmpeg`
- **Embeddings & Vector Store:** HuggingFace `sentence-transformers/all-MiniLM-L6-v2` + `ChromaDB`
- **Document Parsing:** `pypdf` (`PyPDFLoader`)

---

## 🏗️ Multimodal RAG Architecture

```text
PDFs    → PyPDFLoader → RecursiveCharacterTextSplitter ──┐
Images  → BLIP Vision + RapidOCR → Synthesis ────────────┼→ all-MiniLM-L6-v2 → ChromaDB
Audio   → Groq Whisper (segments + timestamps) ──────────┤         ↓
Video   → OpenCV Frames (BLIP/OCR) + Audio (Whisper) ────┘   Filtered Retriever
                                                                   ↓
User Query + Chat History → Grounded Groq LLM Prompt → Answer + Page / Timestamp Citations
```

---

## 📁 Project Structure

```text
rag_chatbot/
├── .streamlit/config.toml        # Light SaaS theme settings
├── data/
│   ├── documents/                # Pre-indexed PDF files
│   └── uploads/                  # Uploaded PDFs (gitignored)
├── src/
│   ├── media/
│   │   ├── image_processor.py    # Image validation, BLIP captioning, RapidOCR, Groq Q&A
│   │   ├── audio_processor.py    # Audio validation, Groq Whisper STT, timestamps, Q&A
│   │   └── video_processor.py    # OpenCV frame sampling, ffmpeg audio extraction, synthesis
│   ├── ui/
│   │   ├── styles.py             # SaaS CSS design tokens
│   │   ├── components.py         # Cards, badges, source citation panels, footer
│   │   └── pages.py              # Dashboard, AI Chat, My Documents, Media pages, History, Settings
│   ├── document_loader.py        # PyPDF loader
│   ├── chunking.py               # Text splitter
│   ├── embeddings.py             # HuggingFace embedding loader
│   ├── vector_store.py           # ChromaDB persistence, fast metadata reader, deduplication
│   ├── retrieval.py              # Document & media_type filtered retrieval + scored search
│   └── rag_chain.py              # Context-aware RAG QA, conversational mode, summarization
├── tests/
│   ├── test_rag_features.py      # Core RAG & stats tests
│   └── test_multimodal.py        # Image, audio, video & media indexing tests
├── app.py                        # Streamlit entry point
├── requirements.txt              # Pinned runtime dependencies
├── .env                          # API keys (gitignored)
└── README.md
```

---

## ⚙️ Installation & Windows PowerShell Commands

1. **Activate the virtual environment:**
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install / sync dependencies (when setting up fresh):**
   ```powershell
   python -m pip install -r requirements.txt
   ```

3. **Configure environment variables in `.env`:**
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   ```
   Optional overrides: `GROQ_MODEL`, `GROQ_WHISPER_MODEL`, `GROQ_VISION_MODEL`.

4. **Run the application:**
   ```powershell
   python -m streamlit run app.py --server.headless true --server.fileWatcherType none
   ```
   Open **`http://localhost:8501`** in your browser.

5. **Run unit tests:**
   ```powershell
   python -m unittest discover -s tests -v
   ```
