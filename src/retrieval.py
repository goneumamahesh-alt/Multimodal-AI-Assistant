import os

from src.vector_store import get_vector_store


def _document_filter(selected_documents, media_types=None):
    if selected_documents is None and not media_types:
        return None

    conditions = []
    if selected_documents is not None:
        document_ids = []
        sources = []
        for selected_document in selected_documents:
            if selected_document.startswith("legacy:"):
                sources.append(selected_document[len("legacy:"):])
            else:
                document_ids.append(selected_document)

        doc_conditions = []
        if document_ids:
            doc_conditions.append({"document_id": {"$in": document_ids}})
        if sources:
            doc_conditions.append({"source": {"$in": sources}})

        if not doc_conditions:
            return {"document_id": "__no_selected_documents__"}
        conditions.append(doc_conditions[0] if len(doc_conditions) == 1 else {"$or": doc_conditions})

    if media_types:
        conditions.append({"media_type": {"$in": list(media_types)}})

    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


def get_retriever(top_k=3, selected_documents=None, media_types=None):
    search_kwargs = {"k": top_k}
    document_filter = _document_filter(selected_documents, media_types=media_types)
    if document_filter is not None:
        search_kwargs["filter"] = document_filter

    return get_vector_store().as_retriever(search_kwargs=search_kwargs)


def search_documents(query, top_k=3, selected_documents=None, media_types=None):
    """Search ChromaDB and return snippets with metadata and relevance scores when available."""
    cleaned_query = (query or "").strip()
    if not cleaned_query:
        return []

    vector_store = get_vector_store()
    document_filter = _document_filter(selected_documents, media_types=media_types)
    search_kwargs = {"k": top_k}
    if document_filter is not None:
        search_kwargs["filter"] = document_filter

    scored_results = []
    if hasattr(vector_store, "similarity_search_with_relevance_scores"):
        scored_results = vector_store.similarity_search_with_relevance_scores(
            cleaned_query,
            **search_kwargs
        )
    else:
        docs = vector_store.similarity_search(cleaned_query, **search_kwargs)
        scored_results = [(doc, None) for doc in docs]

    results = []
    for document, score in scored_results:
        metadata = document.metadata or {}
        source = metadata.get("source")
        filename = metadata.get("source_filename")
        if not filename and source:
            filename = os.path.basename(source)

        page = metadata.get("page_label")
        if page is None and isinstance(metadata.get("page"), int):
            page = metadata["page"] + 1

        results.append({
            "filename": filename or "Unknown Document",
            "page": page,
            "timestamp": metadata.get("timestamp"),
            "media_type": metadata.get("media_type", "pdf"),
            "text": document.page_content,
            "score": float(score) if score is not None else None,
            "document_id": metadata.get("document_id"),
            "source": source,
        })

    return results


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