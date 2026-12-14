"""Audio upload, multi-provider speech-to-text transcription, summarization, and indexing."""

import os
import tempfile
from pathlib import Path

from groq import Groq
from langchain_core.documents import Document

from src.media.providers import (
    transcribe_audio_with_gemini,
    transcribe_audio_with_openai,
)
from src.rag_chain import create_llm
from src.vector_store import add_media_documents


SUPPORTED_AUDIO_EXTENSIONS = (".wav", ".mp3", ".m4a")
DEFAULT_WHISPER_MODEL = "whisper-large-v3-turbo"
MAX_AUDIO_API_BYTES = 25 * 1024 * 1024  # 25 MB limit across Whisper / audio endpoints


def format_timestamp(seconds):
    """Format seconds into MM:SS."""
    if seconds is None:
        return "00:00"
    total = max(0, int(round(float(seconds))))
    minutes, secs = divmod(total, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def validate_audio_file(filename, raw_bytes, max_bytes=None):
    """Validate audio extension, non-empty payload, and size limits."""
    safe_name = Path(filename).name
    ext = Path(safe_name).suffix.lower()
    if ext not in SUPPORTED_AUDIO_EXTENSIONS:
        raise ValueError(
            f"Unsupported audio format '{ext}'. Supported: {', '.join(SUPPORTED_AUDIO_EXTENSIONS)}"
        )
    if not raw_bytes:
        raise ValueError("The uploaded audio file is empty.")

    effective_limit = MAX_AUDIO_API_BYTES
    if max_bytes is not None:
        effective_limit = min(max_bytes, MAX_AUDIO_API_BYTES)

    if len(raw_bytes) > effective_limit:
        limit_mb = effective_limit / (1024 * 1024)
        raise ValueError(
            f"Audio file size ({len(raw_bytes) / (1024 * 1024):.1f} MB) exceeds the {limit_mb:.0f} MB transcription limit."
        )

    return {
        "filename": safe_name,
        "format": ext.lstrip(".").upper(),
        "size_bytes": len(raw_bytes),
    }


def _transcribe_with_groq(safe_name, raw_bytes):
    model_id = os.getenv("GROQ_WHISPER_MODEL", DEFAULT_WHISPER_MODEL)
    client = Groq()

    with tempfile.TemporaryDirectory() as tmp_dir:
        temp_path = Path(tmp_dir) / safe_name
        temp_path.write_bytes(raw_bytes)
        with temp_path.open("rb") as audio_file:
            transcription = client.audio.transcriptions.create(
                file=(safe_name, audio_file.read()),
                model=model_id,
                response_format="verbose_json",
                timestamp_granularities=["segment"],
                temperature=0.0,
            )

    full_text = getattr(transcription, "text", None) or ""
    duration = getattr(transcription, "duration", None)
    raw_segments = getattr(transcription, "segments", None) or []

    segments = []
    for seg in raw_segments:
        if isinstance(seg, dict):
            start = seg.get("start")
            end = seg.get("end")
            text = (seg.get("text") or "").strip()
        else:
            start = getattr(seg, "start", None)
            end = getattr(seg, "end", None)
            text = (getattr(seg, "text", "") or "").strip()
        if text:
            segments.append({
                "start": start,
                "end": end,
                "timestamp": f"{format_timestamp(start)} - {format_timestamp(end)}",
                "text": text,
            })

    if not full_text.strip() and segments:
        full_text = " ".join(s["text"] for s in segments)

    return {
        "model": f"Groq ({model_id})",
        "text": full_text.strip(),
        "duration": duration,
        "segments": segments,
    }


def transcribe_audio_bytes(filename, raw_bytes, stt_provider="auto"):
    """Transcribe audio bytes via Groq Whisper, Gemini, or OpenAI with fallback."""
    safe_name = Path(filename).name
    ext = Path(safe_name).suffix.lower()
    pref = (stt_provider or "auto").lower()
    order = {
        "groq": ["groq"],
        "gemini": ["gemini"],
        "openai": ["openai"],
    }.get(pref, ["groq", "gemini", "openai"])

    errors = []
    for candidate in order:
        try:
            if candidate == "groq" and os.getenv("GROQ_API_KEY", "").strip():
                return _transcribe_with_groq(safe_name, raw_bytes)
            if candidate == "gemini" and os.getenv("GEMINI_API_KEY", "").strip():
                return transcribe_audio_with_gemini(safe_name, raw_bytes, ext)
            if candidate == "openai" and os.getenv("OPENAI_API_KEY", "").strip():
                return transcribe_audio_with_openai(safe_name, raw_bytes)
        except Exception as exc:
            errors.append(f"{candidate}: {exc}")

    raise RuntimeError(
        "Audio transcription failed across configured providers: "
        + (" | ".join(errors) if errors else "No audio transcription API key configured.")
    )


def summarize_audio_transcript(filename, transcript_text, segments, question=None):
    """Summarize an audio transcript or answer a specific question grounded in it."""
    if not transcript_text and not segments:
        return "No speech was detected in the audio file."

    timestamped_lines = (
        "\n".join(f"[{s['timestamp']}] {s['text']}" for s in segments)
        if segments
        else transcript_text
    )
    llm = create_llm()
    task = (
        f"Answer this user question based strictly on the transcript (include timestamps where relevant): {question}"
        if question
        else (
            "Provide:\n"
            "1. A concise summary of the audio.\n"
            "2. Important key points as bullet items (referencing timestamps when available)."
        )
    )
    prompt = f"""
You are Multimodal AI Assistant analyzing the audio transcript of "{filename}".
Use ONLY information explicitly present in the transcript below.

<transcript>
{timestamped_lines}
</transcript>

{task}
"""
    response = llm.invoke(prompt)
    content = response.content
    return content if isinstance(content, str) else str(content)


def analyze_audio(
    filename,
    raw_bytes,
    question=None,
    max_bytes=None,
    index_in_chroma=True,
    stt_provider="auto",
):
    """Validate, transcribe, summarize, and optionally index an audio file into ChromaDB."""
    metadata = validate_audio_file(filename, raw_bytes, max_bytes=max_bytes)
    transcription = transcribe_audio_bytes(
        metadata["filename"],
        raw_bytes,
        stt_provider=stt_provider,
    )
    analysis = summarize_audio_transcript(
        metadata["filename"],
        transcription["text"],
        transcription["segments"],
        question=question,
    )

    index_result = {"status": "skipped", "chunks": 0, "document_id": None}
    if index_in_chroma and (transcription["text"] or transcription["segments"]):
        docs = []
        if transcription["segments"]:
            for seg in transcription["segments"]:
                docs.append(
                    Document(
                        page_content=f"[{seg['timestamp']}] {seg['text']}",
                        metadata={
                            "source": f"media/audio/{metadata['filename']}",
                            "timestamp": seg["timestamp"],
                        },
                    )
                )
        else:
            docs.append(
                Document(
                    page_content=transcription["text"],
                    metadata={
                        "source": f"media/audio/{metadata['filename']}",
                        "timestamp": "00:00",
                    },
                )
            )

        index_result = add_media_documents(
            metadata["filename"],
            raw_bytes,
            docs,
            media_type="audio",
        )

    return {
        "filename": metadata["filename"],
        "metadata": metadata,
        "duration": transcription["duration"],
        "whisper_model": transcription["model"],
        "transcript": transcription["text"],
        "segments": transcription["segments"],
        "analysis": analysis,
        "index_status": index_result["status"],
        "chunks": index_result["chunks"],
        "document_id": index_result["document_id"],
    }
