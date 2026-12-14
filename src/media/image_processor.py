"""Image understanding and OCR pipeline (JPG, JPEG, PNG, WEBP)."""

import io
import os
from functools import lru_cache
from pathlib import Path

from langchain_core.documents import Document
from PIL import Image

from src.media.providers import (
    analyze_images_with_gemini,
    analyze_images_with_openai,
)
from src.rag_chain import create_llm
from src.vector_store import add_media_documents


SUPPORTED_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")
BLIP_MODEL_ID = "Salesforce/blip-image-captioning-base"


def validate_image_file(filename, raw_bytes, max_bytes=None):
    """Validate extension, size limit, and readable image bytes; return RGB PIL Image + metadata."""
    safe_name = Path(filename).name
    ext = Path(safe_name).suffix.lower()
    if ext not in SUPPORTED_IMAGE_EXTENSIONS:
        raise ValueError(
            f"Unsupported image format '{ext}'. Supported: {', '.join(SUPPORTED_IMAGE_EXTENSIONS)}"
        )
    if not raw_bytes:
        raise ValueError("The uploaded image file is empty.")
    if max_bytes is not None and len(raw_bytes) > max_bytes:
        limit_mb = max_bytes / (1024 * 1024)
        raise ValueError(f"Image exceeds the {limit_mb:.0f} MB upload limit.")

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.verify()
        image = Image.open(io.BytesIO(raw_bytes))
        fmt = image.format or ext.lstrip(".").upper()
        rgb_image = image.convert("RGB")
    except Exception as exc:
        raise ValueError(f"Invalid or corrupted image file: {exc}") from exc

    return rgb_image, {
        "filename": safe_name,
        "format": fmt,
        "width": rgb_image.width,
        "height": rgb_image.height,
        "size_bytes": len(raw_bytes),
    }


@lru_cache(maxsize=1)
def _get_ocr_engine():
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR()


@lru_cache(maxsize=1)
def _get_blip_model():
    from transformers import BlipForConditionalGeneration, BlipProcessor

    processor = BlipProcessor.from_pretrained(BLIP_MODEL_ID)
    model = BlipForConditionalGeneration.from_pretrained(BLIP_MODEL_ID)
    return processor, model


def extract_ocr_text(rgb_image):
    """Extract visible text from a PIL RGB image using RapidOCR."""
    import numpy as np

    engine = _get_ocr_engine()
    result, _ = engine(np.array(rgb_image))
    if not result:
        return ""

    lines = []
    for item in result:
        if len(item) >= 2 and item[1]:
            text = str(item[1]).strip()
            if text:
                lines.append(text)
    return "\n".join(lines)


def generate_image_caption(rgb_image):
    """Generate a visual caption using local BLIP vision model."""
    import torch

    processor, model = _get_blip_model()
    inputs = processor(images=rgb_image, return_tensors="pt")
    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=60)
    return processor.decode(output_ids[0], skip_special_tokens=True).strip()


def synthesize_image_analysis(filename, metadata, caption, ocr_text, question=None):
    """Synthesize a structured description or answer from visual caption + OCR using Groq LLM."""
    llm = create_llm()
    ocr_block = ocr_text if ocr_text else "(No readable text detected by OCR)"
    task = (
        f"Answer this user question about the image: {question}"
        if question
        else (
            "Provide a clear, structured analysis of the image: "
            "1) Visual Description, 2) Key Visible Text / Data (if any), "
            "3) Summary of diagram, chart, or screenshot content if applicable."
        )
    )
    prompt = f"""
You are Multimodal AI Assistant analyzing an uploaded image "{filename}".
Use ONLY the observed visual caption, metadata, and extracted OCR text below.
Do not invent visual details that are not supported by the inputs.

<image_metadata>
Format: {metadata['format']}
Dimensions: {metadata['width']}x{metadata['height']}
</image_metadata>

<visual_caption>
{caption or "(Unavailable)"}
</visual_caption>

<ocr_text>
{ocr_block}
</ocr_text>

{task}
"""
    response = llm.invoke(prompt)
    content = response.content
    return content if isinstance(content, str) else str(content)


def _run_cloud_vision(raw_bytes, ext, filename, ocr_text, question, provider_pref):
    ocr_hint = f"\n\nExtracted OCR text from the image:\n{ocr_text}" if ocr_text else ""
    if question:
        prompt = (
            f"Analyze the uploaded image '{filename}' and answer the user's question accurately "
            f"based only on what is visible in the image.\n\nQuestion: {question}{ocr_hint}"
        )
    else:
        prompt = (
            f"Analyze the uploaded image '{filename}'. Provide:\n"
            "1. Visual Description of what is shown.\n"
            "2. Extracted/Visible Text & Data (if any).\n"
            "3. Concise Summary of any chart, diagram, UI screenshot, or scene."
            f"{ocr_hint}"
        )

    order = {
        "gemini": ["gemini"],
        "openai": ["openai"],
        "local": [],
    }.get(provider_pref, ["gemini", "openai"])

    errors = []
    for candidate in order:
        try:
            if candidate == "gemini" and os.getenv("GEMINI_API_KEY", "").strip():
                return analyze_images_with_gemini([(raw_bytes, ext)], prompt)
            if candidate == "openai" and os.getenv("OPENAI_API_KEY", "").strip():
                return analyze_images_with_openai([(raw_bytes, ext)], prompt)
        except Exception as exc:
            errors.append(f"{candidate}: {exc}")

    if provider_pref in ("gemini", "openai") and errors:
        raise RuntimeError(" | ".join(errors))
    return None


def analyze_image(
    filename,
    raw_bytes,
    question=None,
    max_bytes=None,
    index_in_chroma=True,
    vision_provider="auto",
):
    """Run validation, OCR, cloud/local Vision analysis, and optional ChromaDB indexing."""
    rgb_image, metadata = validate_image_file(filename, raw_bytes, max_bytes=max_bytes)
    ext = Path(metadata["filename"]).suffix.lower()

    ocr_text = extract_ocr_text(rgb_image)
    cloud_res = _run_cloud_vision(
        raw_bytes,
        ext,
        metadata["filename"],
        ocr_text,
        question,
        provider_pref=(vision_provider or "auto").lower(),
    )

    if cloud_res:
        used_provider = cloud_res["provider"]
        analysis = cloud_res["text"]
        caption = analysis.splitlines()[0][:240]
    else:
        used_provider = f"Local BLIP ({BLIP_MODEL_ID}) + Groq"
        caption = generate_image_caption(rgb_image)
        analysis = synthesize_image_analysis(
            metadata["filename"],
            metadata,
            caption,
            ocr_text,
            question=question,
        )

    index_result = {"status": "skipped", "chunks": 0, "document_id": None}
    if index_in_chroma:
        combined_text = (
            f"Image File: {metadata['filename']}\n"
            f"Dimensions: {metadata['width']}x{metadata['height']} ({metadata['format']})\n"
            f"Vision Provider: {used_provider}\n"
            f"Visual Caption: {caption}\n"
            f"OCR Extracted Text:\n{ocr_text or 'None'}\n\n"
            f"Image Analysis:\n{analysis}"
        )
        doc = Document(
            page_content=combined_text,
            metadata={
                "source": f"media/image/{metadata['filename']}",
                "image_width": metadata["width"],
                "image_height": metadata["height"],
            },
        )
        index_result = add_media_documents(
            metadata["filename"],
            raw_bytes,
            [doc],
            media_type="image",
        )

    return {
        "filename": metadata["filename"],
        "metadata": metadata,
        "vision_provider": used_provider,
        "caption": caption,
        "ocr_text": ocr_text,
        "analysis": analysis,
        "index_status": index_result["status"],
        "chunks": index_result["chunks"],
        "document_id": index_result["document_id"],
    }
