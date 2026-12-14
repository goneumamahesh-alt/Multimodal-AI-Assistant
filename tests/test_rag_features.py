import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.documents import Document

from src import rag_chain, retrieval, vector_store


class FakeVectorStore:
    def __init__(self, documents=None):
        self.documents = list(documents or [])

    def get(self, where=None, limit=None, include=None):
        documents = self.documents
        if where:
            key, value = next(iter(where.items()))
            documents = [
                document
                for document in documents
                if document.metadata.get(key) == value
            ]
        if limit is not None:
            documents = documents[:limit]
        return {
            "ids": [str(index) for index in range(len(documents))],
            "metadatas": [document.metadata for document in documents]
        }

    def add_documents(self, documents):
        self.documents.extend(documents)

    def as_retriever(self, search_kwargs):
        self.search_kwargs = search_kwargs
        return self

    def invoke(self, question):
        return self.documents[:self.search_kwargs["k"]]


class RagFeatureTests(unittest.TestCase):
    def test_upload_adds_pdf_metadata_and_skips_duplicate_content(self):
        fake_store = FakeVectorStore()
        page = Document(
            page_content="Inheritance lets a class reuse behavior.",
            metadata={"source": "uploaded.pdf", "page": 0}
        )

        with tempfile.TemporaryDirectory() as upload_dir:
            with (
                patch.object(vector_store, "UPLOAD_DIR", Path(upload_dir)),
                patch.object(vector_store, "get_vector_store", return_value=fake_store),
                patch.object(vector_store, "load_pdf", return_value=[page]) as load_pdf,
                patch.object(vector_store, "split_documents", side_effect=lambda pages: pages)
            ):
                first = vector_store.add_uploaded_pdf("java.pdf", b"%PDF sample")
                second = vector_store.add_uploaded_pdf("java-copy.pdf", b"%PDF sample")

        self.assertEqual(first["status"], "added")
        self.assertEqual(second["status"], "duplicate")
        self.assertEqual(load_pdf.call_count, 1)
        metadata = fake_store.documents[0].metadata
        self.assertEqual(metadata["source_filename"], "java.pdf")
        self.assertTrue(metadata["document_id"])
        self.assertEqual(metadata["page"], 0)

    def test_existing_pdf_with_same_bytes_is_not_reindexed(self):
        pdf_path = vector_store.PROJECT_ROOT / "data" / "documents" / "core_java_interview_qa.pdf"
        content = pdf_path.read_bytes()
        fake_store = FakeVectorStore([
            Document(
                page_content="Existing chunk",
                metadata={"source": "data/documents/core_java_interview_qa.pdf"}
            )
        ])

        with (
            patch.object(vector_store, "get_vector_store", return_value=fake_store),
            patch.object(vector_store, "load_pdf") as load_pdf
        ):
            result = vector_store.add_uploaded_pdf("duplicate.pdf", content)

        self.assertEqual(result["status"], "duplicate")
        load_pdf.assert_not_called()

    def test_retriever_uses_top_k_and_selected_documents(self):
        fake_store = FakeVectorStore()

        with patch.object(retrieval, "get_vector_store", return_value=fake_store):
            retrieval.get_retriever(
                top_k=5,
                selected_documents=["upload-id", "legacy:data/documents/java.pdf"]
            )

        self.assertEqual(fake_store.search_kwargs["k"], 5)
        self.assertEqual(
            fake_store.search_kwargs["filter"],
            {
                "$or": [
                    {"document_id": {"$in": ["upload-id"]}},
                    {"source": {"$in": ["data/documents/java.pdf"]}}
                ]
            }
        )

    def test_empty_retrieval_returns_exact_fallback_without_calling_llm(self):
        class EmptyRetriever:
            def invoke(self, question):
                return []

        with (
            patch.object(rag_chain, "get_retriever", return_value=EmptyRetriever()),
            patch.object(rag_chain, "create_llm") as create_llm
        ):
            result = rag_chain.ask_question("Unsupported question")

        self.assertEqual(
            result,
            {"answer": "I don't know based on the provided documents.", "sources": []}
        )
        create_llm.assert_not_called()

    def test_answer_sources_use_retrieved_metadata_and_context(self):
        document = Document(
            page_content="A subclass inherits members from its superclass.",
            metadata={
                "source": "data/uploads/file-hash.pdf",
                "source_filename": "inheritance.pdf",
                "document_id": "file-hash",
                "page": 6,
                "page_label": "7"
            }
        )

        class Retriever:
            def invoke(self, question):
                return [document]

        class Llm:
            def invoke(self, prompt):
                self.prompt = prompt
                return type("Response", (), {"content": "A subclass inherits members."})()

        llm = Llm()
        with (
            patch.object(rag_chain, "get_retriever", return_value=Retriever()),
            patch.object(rag_chain, "create_llm", return_value=llm)
        ):
            result = rag_chain.ask_question("What does a subclass do?")

        self.assertEqual(result["answer"], "A subclass inherits members.")
        self.assertEqual(
            result["sources"],
            [{
                "filename": "inheritance.pdf",
                "page": "7",
                "text": document.page_content
            }]
        )
        self.assertIn(document.page_content, llm.prompt)
        self.assertIn("I don't know based on the provided documents.", llm.prompt)

    def test_knowledge_base_stats_aggregates_real_chunks_and_pages(self):
        fake_store = FakeVectorStore([
            Document(
                page_content="Chunk 1",
                metadata={
                    "source": "data/uploads/doc1.pdf",
                    "source_filename": "guide.pdf",
                    "document_id": "doc1",
                    "total_pages": 12,
                    "page": 0,
                }
            ),
            Document(
                page_content="Chunk 2",
                metadata={
                    "source": "data/uploads/doc1.pdf",
                    "source_filename": "guide.pdf",
                    "document_id": "doc1",
                    "total_pages": 12,
                    "page": 1,
                }
            ),
            Document(
                page_content="Legacy chunk",
                metadata={
                    "source": "data/documents/legacy.pdf",
                    "page": 4,
                }
            ),
        ])

        with patch.object(vector_store, "get_vector_store", return_value=fake_store):
            stats = vector_store.get_knowledge_base_stats()

        self.assertEqual(stats["total_documents"], 2)
        self.assertEqual(stats["indexed_documents"], 2)
        self.assertEqual(stats["total_chunks"], 3)
        self.assertEqual(stats["total_pages"], 13)

    def test_search_documents_returns_metadata_and_relevance_scores(self):
        doc = Document(
            page_content="Polymorphism allows methods to take many forms.",
            metadata={
                "source": "data/uploads/hash.pdf",
                "source_filename": "oop.pdf",
                "document_id": "hash",
                "page": 2,
                "page_label": "3",
            }
        )

        class ScoredStore:
            def similarity_search_with_relevance_scores(self, query, k=3, filter=None):
                self.captured = (query, k, filter)
                return [(doc, 0.875)]

        store = ScoredStore()
        with patch.object(retrieval, "get_vector_store", return_value=store):
            results = retrieval.search_documents("polymorphism", top_k=4, selected_documents=["hash"])

        self.assertEqual(store.captured[0], "polymorphism")
        self.assertEqual(store.captured[1], 4)
        self.assertEqual(store.captured[2], {"document_id": {"$in": ["hash"]}})
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["filename"], "oop.pdf")
        self.assertEqual(results[0]["page"], "3")
        self.assertAlmostEqual(results[0]["score"], 0.875)

    def test_get_model_info_never_exposes_api_key(self):
        with patch.dict("os.environ", {"GROQ_API_KEY": "secret-test-key-value", "GROQ_MODEL": "test-model"}):
            info = rag_chain.get_model_info()

        self.assertEqual(info["llm_model"], "test-model")
        self.assertTrue(info["api_key_configured"])
        self.assertNotIn("secret-test-key-value", str(info))

    def test_ask_question_uses_chat_history_for_followup(self):
        doc = Document(
            page_content="Inheritance supports single and multilevel class hierarchies.",
            metadata={"source": "data/documents/core_java_interview_qa.pdf", "page": 1}
        )

        class Retriever:
            def invoke(self, query):
                self.query = query
                return [doc]

        class Llm:
            def invoke(self, prompt):
                self.prompt = prompt
                return type("Response", (), {"content": "Java supports single and multilevel inheritance."})()

        retriever = Retriever()
        llm = Llm()
        history = [
            {"role": "user", "content": "What is inheritance in Java?"},
            {"role": "assistant", "content": "Inheritance lets a class reuse members."},
        ]
        with (
            patch.object(rag_chain, "get_retriever", return_value=retriever),
            patch.object(rag_chain, "create_llm", return_value=llm),
        ):
            result = rag_chain.ask_question("Give types", chat_history=history)

        self.assertIn("What is inheritance in Java?", retriever.query)
        self.assertIn("Give types", retriever.query)
        self.assertIn("Inheritance lets a class reuse members.", llm.prompt)
        self.assertEqual(result["answer"], "Java supports single and multilevel inheritance.")

    def test_summarize_document_uses_stored_chunks(self):
        class Llm:
            def invoke(self, prompt):
                self.prompt = prompt
                return type("Response", (), {"content": "Summary of Java guide."})()

        llm = Llm()
        with (
            patch.object(
                rag_chain,
                "get_document_chunks",
                return_value={"filename": "java.pdf", "chunks": ["Chunk A", "Chunk B"], "metadatas": []},
            ),
            patch.object(rag_chain, "create_llm", return_value=llm),
        ):
            res = rag_chain.summarize_document("doc-1")

        self.assertEqual(res["filename"], "java.pdf")
        self.assertEqual(res["chunks_used"], 2)
        self.assertEqual(res["summary"], "Summary of Java guide.")
        self.assertIn("Chunk A", llm.prompt)

    def test_retriever_filters_by_media_types(self):
        fake_store = FakeVectorStore()
        with patch.object(retrieval, "get_vector_store", return_value=fake_store):
            retrieval.get_retriever(top_k=3, selected_documents=["img-1"], media_types=["image"])

        self.assertEqual(
            fake_store.search_kwargs["filter"],
            {"$and": [{"document_id": {"$in": ["img-1"]}}, {"media_type": {"$in": ["image"]}}]},
        )


if __name__ == "__main__":
    unittest.main()

