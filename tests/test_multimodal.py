import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from langchain_core.documents import Document
from PIL import Image

from src import rag_chain, vector_store
from src.media import audio_processor, image_processor, providers, video_processor
from tests.test_rag_features import FakeVectorStore


class MultimodalPipelineTests(unittest.TestCase):
    def _make_png_bytes(self, width=120, height=80):
        img = Image.new("RGB", (width, height), color=(240, 245, 255))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    def test_validate_image_file_accepts_png_and_rejects_invalid(self):
        raw = self._make_png_bytes(160, 90)
        rgb, meta = image_processor.validate_image_file("sample.png", raw)
        self.assertEqual(rgb.size, (160, 90))
        self.assertEqual(meta["format"], "PNG")

        with self.assertRaises(ValueError):
            image_processor.validate_image_file("bad.gif", raw)
        with self.assertRaises(ValueError):
            image_processor.validate_image_file("tiny.png", raw, max_bytes=10)
        with self.assertRaises(ValueError):
            image_processor.validate_image_file("corrupt.png", b"not-an-image")

    def test_validate_audio_file_and_timestamp_formatting(self):
        self.assertEqual(audio_processor.format_timestamp(0), "00:00")
        self.assertEqual(audio_processor.format_timestamp(65.4), "01:05")
        self.assertEqual(audio_processor.format_timestamp(3661), "01:01:01")

        meta = audio_processor.validate_audio_file("meeting.mp3", b"ID3-audio-bytes")
        self.assertEqual(meta["format"], "MP3")

        with self.assertRaises(ValueError):
            audio_processor.validate_audio_file("clip.aac", b"123")
        with self.assertRaises(ValueError):
            audio_processor.validate_audio_file("empty.wav", b"")

    def test_add_media_documents_deduplicates_by_content_hash(self):
        fake_store = FakeVectorStore()
        doc = Document(page_content="Sample OCR text", metadata={"timestamp": "00:05"})

        with patch.object(vector_store, "get_vector_store", return_value=fake_store):
            first = vector_store.add_media_documents("shot.png", b"img-bytes", [doc], media_type="image")
            second = vector_store.add_media_documents("shot-copy.png", b"img-bytes", [doc], media_type="image")

        self.assertEqual(first["status"], "added")
        self.assertEqual(second["status"], "duplicate")
        self.assertEqual(fake_store.documents[0].metadata["media_type"], "image")
        self.assertEqual(fake_store.documents[0].metadata["source_filename"], "shot.png")
        self.assertEqual(fake_store.documents[0].metadata["timestamp"], "00:05")

    def test_extract_representative_frames_reads_real_mp4(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            mp4_path = Path(tmp_dir) / "sample.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(mp4_path), fourcc, 5.0, (160, 120))
            self.assertTrue(writer.isOpened())
            try:
                for i in range(10):
                    frame = np.full((120, 160, 3), fill_value=20 * i, dtype=np.uint8)
                    writer.write(frame)
            finally:
                writer.release()

            extracted = video_processor.extract_representative_frames(mp4_path, max_frames=4)

        self.assertEqual(extracted["width"], 160)
        self.assertEqual(extracted["height"], 120)
        self.assertGreaterEqual(len(extracted["frames"]), 2)
        self.assertLessEqual(len(extracted["frames"]), 4)
        self.assertTrue(extracted["frames"][0]["png_bytes"])

    def test_provider_status_never_exposes_api_keys(self):
        with patch.dict(
            "os.environ",
            {
                "GROQ_API_KEY": "gsk_secret_123",
                "OPENAI_API_KEY": "sk_secret_456",
                "GEMINI_API_KEY": "AQ_secret_789",
            },
        ):
            status = providers.get_provider_status()
            info = rag_chain.get_model_info()

        combined = f"{status} {info}"
        self.assertTrue(status["groq_configured"])
        self.assertTrue(status["openai_configured"])
        self.assertTrue(status["gemini_configured"])
        self.assertNotIn("gsk_secret_123", combined)
        self.assertNotIn("sk_secret_456", combined)
        self.assertNotIn("AQ_secret_789", combined)


if __name__ == "__main__":
    unittest.main()
