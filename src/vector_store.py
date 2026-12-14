import hashlib
import os
import threading
from datetime import datetime
from functools import lru_cache
from pathlib import Path

from src.chunking import split_documents
from src.document_loader import load_pdf


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PDF_PATH = PROJECT_ROOT / "data" / "documents" / "core_java_interview_qa.pdf"
UPLOAD_DIR = PROJECT_ROOT / "data" / "uploads"
DB_PATH = str(PROJECT_ROOT / "chroma_db")
_CHROMA_LOCK = threading.Lock()


@lru_cache(maxsize=1)
def get_vector_store():
    from langchain_community.vectorstores import Chroma
    from src.embeddings import create_embedding_model

    return Chroma(
        persist_directory=DB_PATH,
        embedding_function=create_embedding_model()
    )


@lru_cache(maxsize=1)
def _get_chroma_client():
    import chromadb

    return chromadb.PersistentClient(path=DB_PATH)


def _read_collection(where=None, limit=None, include=None):
    """Read Chroma metadata/documents quickly without cold-loading PyTorch when unmocked."""
    include_fields = include or ["metadatas"]
    is_real_cached_fn = hasattr(get_vector_store, "cache_info") and hasattr(
        get_vector_store, "__wrapped__"
    )
    if not is_real_cached_fn or get_vector_store.cache_info().currsize > 0:
        kwargs = {"include": include_fields}
        if where is not None:
            kwargs["where"] = where
        if limit is not None:
            kwargs["limit"] = limit
        return get_vector_store().get(**kwargs)

    if not Path(DB_PATH).exists():
        return {"ids": [], "metadatas": [], "documents": []}

    kwargs = {"include": include_fields}
    if where is not None:
        kwargs["where"] = where
    if limit is not None:
        kwargs["limit"] = limit

    with _CHROMA_LOCK:
        try:
            collection = _get_chroma_client().get_or_create_collection("langchain")
            return collection.get(**kwargs)
        except KeyError:
            _get_chroma_client.cache_clear()
            return get_vector_store().get(**kwargs)


def _resolve_source_path(source):
    if not source:
        return None
    source_path = Path(source)
    if not source_path.is_absolute():
        source_path = PROJECT_ROOT / source_path
    return source_path if source_path.is_file() else None


def list_document_details():
    """Return real per-document metadata aggregated from ChromaDB chunks."""
    metadata_rows = _read_collection(include=["metadatas"]).get("metadatas") or []
    documents = {}

    for metadata in metadata_rows:
        source = metadata.get("source")
        filename = metadata.get("source_filename")
        document_id = metadata.get("document_id")

        if not source and not document_id:
            continue

        key = document_id or f"legacy:{source}"
        if not filename:
            filename = Path(source).name if source else "Unknown Document"

        entry = documents.get(key)
        if entry is None:
            source_path = _resolve_source_path(source)
            stat = source_path.stat() if source_path else None
            title = metadata.get("title")
            if title in ("(unspecified)", ""):
                title = None

            entry = {
                "id": key,
                "filename": filename,
                "source": source,
                "media_type": metadata.get("media_type", "pdf"),
                "origin": "uploaded" if document_id else "preindexed",
                "indexed": True,
                "chunks": 0,
                "total_pages": None,
                "_pages_seen": set(),
                "title": title,
                "file_size_bytes": stat.st_size if stat else None,
                "modified_at": datetime.fromtimestamp(stat.st_mtime) if stat else None,
            }
            documents[key] = entry

        entry["chunks"] += 1
        total_pages = metadata.get("total_pages")
        if isinstance(total_pages, int) and total_pages > 0:
            entry["total_pages"] = total_pages
        page = metadata.get("page")
        if isinstance(page, int):
            entry["_pages_seen"].add(page)

    results = []
    for entry in documents.values():
        pages_seen = entry.pop("_pages_seen")
        if entry["total_pages"] is None and pages_seen:
            entry["total_pages"] = len(pages_seen)
        results.append(entry)

    return sorted(results, key=lambda document: document["filename"].lower())


def get_document_chunks(document_id, limit=12):
    """Fetch stored text chunks and filename for a given document ID."""
    if document_id.startswith("legacy:"):
        where = {"source": document_id[len("legacy:"):]}
    else:
        where = {"document_id": document_id}

    result = _read_collection(where=where, limit=limit, include=["documents", "metadatas"])
    docs = result.get("documents") or []
    metas = result.get("metadatas") or []
    filename = None
    for meta in metas:
        if meta:
            filename = meta.get("source_filename") or (
                Path(meta["source"]).name if meta.get("source") else None
            )
            if filename:
                break
    return {"filename": filename or document_id, "chunks": docs, "metadatas": metas}


def list_indexed_documents():
    return [
        {
            "id": document["id"],
            "filename": document["filename"],
            "source": document["source"],
        }
        for document in list_document_details()
    ]


def get_knowledge_base_stats():
    """Compute real knowledge base statistics from indexed ChromaDB documents."""
    documents = list_document_details()
    total_pages = sum(doc["total_pages"] or 0 for doc in documents)
    total_chunks = sum(doc["chunks"] for doc in documents)
    recent_documents = sorted(
        documents,
        key=lambda doc: (
            doc["modified_at"] is not None,
            doc["modified_at"] or datetime.min,
            doc["filename"].lower(),
        ),
        reverse=True,
    )
    return {
        "total_documents": len(documents),
        "indexed_documents": sum(1 for doc in documents if doc["indexed"]),
        "total_pages": total_pages,
        "total_chunks": total_chunks,
        "documents": documents,
        "recent_documents": recent_documents,
    }


def _file_sha256(content):
    return hashlib.sha256(content).hexdigest()


def _already_indexed(vector_store, document_id):
    existing = vector_store.get(
        where={"document_id": document_id},
        limit=1,
        include=["metadatas"]
    )
    if existing["ids"]:
        return True

    metadata_rows = vector_store.get(include=["metadatas"])["metadatas"]
    checked_sources = set()
    for metadata in metadata_rows:
        source = metadata.get("source")
        if not source or source in checked_sources or metadata.get("document_id"):
            continue
        checked_sources.add(source)

        source_path = Path(source)
        if not source_path.is_absolute():
            source_path = PROJECT_ROOT / source_path
        if source_path.is_file():
            with source_path.open("rb") as source_file:
                if _file_sha256(source_file.read()) == document_id:
                    return True

    return False


def add_uploaded_pdf(filename, content):
    safe_filename = Path(filename).name
    if not safe_filename.lower().endswith(".pdf"):
        raise ValueError("Only PDF files can be added.")
    if not content:
        raise ValueError("The uploaded PDF is empty.")

    document_id = _file_sha256(content)
    vector_store = get_vector_store()
    if _already_indexed(vector_store, document_id):
        return {"status": "duplicate", "filename": safe_filename}

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = UPLOAD_DIR / f"{document_id}.pdf"
    created_pdf = not pdf_path.exists()
    pdf_path.write_bytes(content)

    try:
        pages = load_pdf(str(pdf_path))
        for page in pages:
            page.metadata["source_filename"] = safe_filename
            page.metadata["document_id"] = document_id
            page.metadata["media_type"] = "pdf"
        chunks = split_documents(pages)
        if not chunks:
            raise ValueError("No readable text was found in the PDF.")

        vector_store.add_documents(documents=chunks)
    except Exception:
        if created_pdf and pdf_path.exists():
            os.remove(pdf_path)
        raise

    return {
        "status": "added",
        "filename": safe_filename,
        "chunks": len(chunks)
    }


def add_media_documents(filename, raw_bytes, documents, media_type):
    """Chunk, deduplicate, and index extracted media text documents into ChromaDB."""
    safe_filename = Path(filename).name
    if not raw_bytes:
        raise ValueError("Uploaded media file is empty.")
    if not documents:
        raise ValueError(f"No readable content could be extracted from {safe_filename}.")

    document_id = _file_sha256(raw_bytes)
    vector_store = get_vector_store()
    if _already_indexed(vector_store, document_id):
        return {
            "status": "duplicate",
            "document_id": document_id,
            "filename": safe_filename,
            "chunks": 0,
        }

    for doc in documents:
        doc.metadata.setdefault("source", f"media/{media_type}/{safe_filename}")
        doc.metadata["source_filename"] = safe_filename
        doc.metadata["document_id"] = document_id
        doc.metadata["media_type"] = media_type

    chunks = split_documents(documents)
    if not chunks:
        raise ValueError(f"No indexable text chunks were produced for {safe_filename}.")

    vector_store.add_documents(documents=chunks)
    return {
        "status": "added",
        "document_id": document_id,
        "filename": safe_filename,
        "chunks": len(chunks),
    }


def create_vector_store():
    documents = load_pdf(str(PDF_PATH))
    chunks = split_documents(documents)
    vector_store = get_vector_store()
    vector_store.add_documents(documents=chunks)

    print("Total chunks:", len(chunks))
    print("Vector database updated successfully!")
    return vector_store

if __name__ == "__main__":
    create_vector_store()