"""Video upload, representative frame extraction, audio extraction, and multimodal analysis."""

import io
import os
import subprocess
import tempfile
from pathlib import Path

from langchain_core.documents import Document
from PIL import Image

from src.media.audio_processor import format_timestamp, transcribe_audio_bytes
from src.media.image_processor import extract_ocr_text, generate_image_caption
from src.media.providers import (
    analyze_images_with_gemini,
    analyze_images_with_openai,
)
from src.rag_chain import create_llm
from src.vector_store import add_media_documents


SUPPORTED_VIDEO_EXTENSIONS = (".mp4",)


def validate_video_file(filename, raw_bytes, max_bytes=None):
    """Validate MP4 extension, non-empty bytes, and size limits."""
    safe_name = Path(filename).name
    ext = Path(safe_name).suffix.lower()
    if ext not in SUPPORTED_VIDEO_EXTENSIONS:
        raise ValueError(
            f"Unsupported video format '{ext}'. Supported: {', '.join(SUPPORTED_VIDEO_EXTENSIONS)}"
        )
    if not raw_bytes:
        raise ValueError("The uploaded video file is empty.")
    if max_bytes is not None and len(raw_bytes) > max_bytes:
        limit_mb = max_bytes / (1024 * 1024)
        raise ValueError(f"Video exceeds the {limit_mb:.0f} MB upload limit.")

    return {
        "filename": safe_name,
        "format": ext.lstrip(".").upper(),
        "size_bytes": len(raw_bytes),
    }


def extract_representative_frames(video_path, max_frames=6):
    """Extract evenly spaced representative frames with timestamps using OpenCV."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Could not open video file. The MP4 stream may be corrupted or unsupported.")

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        duration_seconds = (total_frames / fps) if (total_frames > 0 and fps > 0) else 0.0

        if total_frames <= 0:
            indices = [0]
        else:
            sample_count = min(max_frames, total_frames)
            if sample_count == 1:
                indices = [0]
            else:
                indices = sorted({
                    int(round(i * (total_frames - 1) / (sample_count - 1)))
                    for i in range(sample_count)
                })

        frames = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                continue

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(frame_rgb)
            buf = io.BytesIO()
            pil_img.save(buf, format="PNG")

            ts_seconds = (idx / fps) if fps > 0 else 0.0
            frames.append({
                "frame_index": idx,
                "timestamp": format_timestamp(ts_seconds),
                "seconds": ts_seconds,
                "image": pil_img,
                "png_bytes": buf.getvalue(),
            })
    finally:
        cap.release()

    if not frames:
        raise ValueError("No readable video frames could be extracted from this MP4.")

    return {
        "total_frames": total_frames,
        "fps": fps,
        "width": width,
        "height": height,
        "duration_seconds": duration_seconds,
        "duration_label": format_timestamp(duration_seconds),
        "frames": frames,
    }


def extract_audio_from_video(video_path, output_audio_path):
    """Extract mono 16kHz MP3 audio from MP4 via imageio-ffmpeg; returns None if silent."""
    import imageio_ffmpeg

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-b:a",
        "64k",
        str(output_audio_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if proc.returncode != 0 or not Path(output_audio_path).is_file() or Path(output_audio_path).stat().st_size == 0:
        return None
    return Path(output_audio_path).read_bytes()


def _analyze_frames_with_cloud_vision(
    filename,
    video_meta,
    frame_notes,
    transcript_data,
    question,
    provider_pref,
):
    timestamps_label = ", ".join(f"Frame {i+1}: {f['timestamp']}" for i, f in enumerate(frame_notes))
    segments = (transcript_data or {}).get("segments") or []
    transcript_text = (transcript_data or {}).get("text") or ""
    if segments:
        audio_block = "\n".join(f"[{s['timestamp']}] {s['text']}" for s in segments)
    elif transcript_text:
        audio_block = transcript_text
    else:
        audio_block = "(No spoken audio track or speech detected)"

    ocr_block = "\n".join(
        f"[{f['timestamp']}] {f['ocr_text']}" for f in frame_notes if f.get("ocr_text")
    ) or "(No OCR text detected in sampled frames)"

    task = (
        f"Answer this user question using the sampled frames and audio transcript: {question}"
        if question
        else (
            "Provide a clear multimodal summary covering:\n"
            "1. Visual progression across the sampled frames (citing frame timestamps).\n"
            "2. Spoken/audio summary & key points (if audio was present).\n"
            "3. Overall takeaway."
        )
    )
    prompt = f"""
You are Multimodal AI Assistant analyzing the video "{filename}".
These {len(frame_notes)} images are representative sampled keyframes out of {video_meta['total_frames']} total frames (duration {video_meta['duration_label']}), ordered as: {timestamps_label}.
Use ONLY what is visible in the sampled frames, the OCR text, and the audio transcript below. Clearly note that visual inspection is based on sampled keyframes.

<ocr_text_by_frame>
{ocr_block}
</ocr_text_by_frame>

<audio_transcript>
{audio_block}
</audio_transcript>

{task}
"""
    images_payload = [(f["png_bytes"], ".png") for f in frame_notes]
    order = {
        "gemini": ["gemini"],
        "openai": ["openai"],
        "local": [],
    }.get(provider_pref, ["gemini", "openai"])

    errors = []
    for candidate in order:
        try:
            if candidate == "gemini" and os.getenv("GEMINI_API_KEY", "").strip():
                return analyze_images_with_gemini(images_payload, prompt)
            if candidate == "openai" and os.getenv("OPENAI_API_KEY", "").strip():
                return analyze_images_with_openai(images_payload, prompt)
        except Exception as exc:
            errors.append(f"{candidate}: {exc}")

    if provider_pref in ("gemini", "openai") and errors:
        raise RuntimeError(" | ".join(errors))
    return None


def synthesize_video_analysis(filename, video_meta, frame_notes, transcript_data, question=None):
    """Combine representative frame analyses and audio transcript using Groq LLM."""
    frames_block = "\n".join(
        f"- [{item['timestamp']}] Visual caption: {item['caption'] or 'N/A'} | OCR text: {item['ocr_text'] or 'None'}"
        for item in frame_notes
    )
    segments = (transcript_data or {}).get("segments") or []
    transcript_text = (transcript_data or {}).get("text") or ""
    if segments:
        audio_block = "\n".join(f"[{s['timestamp']}] {s['text']}" for s in segments)
    elif transcript_text:
        audio_block = transcript_text
    else:
        audio_block = "(No spoken audio track or speech detected)"

    task = (
        f"Answer this user question about the video using the extracted frames and audio transcript: {question}"
        if question
        else (
            "Provide a clear multimodal summary covering:\n"
            "1. Visual progression across the sampled frames (with timestamps).\n"
            "2. Spoken/audio summary & key points (if audio was present).\n"
            "3. Overall takeaway."
        )
    )

    llm = create_llm()
    prompt = f"""
You are Multimodal AI Assistant analyzing the video "{filename}".
Note: Visual information comes from {len(frame_notes)} representative sampled frames out of {video_meta['total_frames']} total frames (duration {video_meta['duration_label']}).
Use ONLY the observed frame captions, OCR text, and audio transcript below. Clearly acknowledge if something is not visible or audible in the sampled frames/transcript.

<sampled_frames>
{frames_block}
</sampled_frames>

<audio_transcript>
{audio_block}
</audio_transcript>

{task}
"""
    response = llm.invoke(prompt)
    content = response.content
    return content if isinstance(content, str) else str(content)


def analyze_video(
    filename,
    raw_bytes,
    question=None,
    max_frames=6,
    max_bytes=None,
    index_in_chroma=True,
    vision_provider="auto",
    stt_provider="auto",
):
    """Extract representative frames & audio from MP4, analyze them, and optionally index in ChromaDB."""
    metadata = validate_video_file(filename, raw_bytes, max_bytes=max_bytes)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = Path(tmp_dir)
        video_path = tmp_root / metadata["filename"]
        video_path.write_bytes(raw_bytes)

        video_meta = extract_representative_frames(video_path, max_frames=max_frames)
        frame_notes = []
        for frame in video_meta["frames"]:
            ocr_text = extract_ocr_text(frame["image"])
            frame_notes.append({
                "timestamp": frame["timestamp"],
                "caption": "",
                "ocr_text": ocr_text,
                "image": frame["image"],
                "png_bytes": frame["png_bytes"],
            })

        audio_path = tmp_root / "extracted_audio.mp3"
        audio_bytes = extract_audio_from_video(video_path, audio_path)
        transcript_data = None
        audio_status = "No audio track detected"
        if audio_bytes:
            if len(audio_bytes) <= 25 * 1024 * 1024:
                transcript_data = transcribe_audio_bytes(
                    "extracted_audio.mp3",
                    audio_bytes,
                    stt_provider=stt_provider,
                )
                audio_status = (
                    f"Transcribed via {transcript_data.get('model')} ({len(transcript_data.get('segments') or [])} segments)"
                    if transcript_data.get("text")
                    else "Audio track silent / no speech detected"
                )
            else:
                audio_status = "Extracted audio exceeded 25 MB Whisper limit"

    cloud_res = _analyze_frames_with_cloud_vision(
        metadata["filename"],
        video_meta,
        frame_notes,
        transcript_data,
        question,
        provider_pref=(vision_provider or "auto").lower(),
    )

    if cloud_res:
        used_vision = cloud_res["provider"]
        analysis = cloud_res["text"]
        for note in frame_notes:
            note["caption"] = f"Analyzed via {used_vision}"
            note.pop("image", None)
    else:
        used_vision = "Local BLIP + Groq"
        for note in frame_notes:
            note["caption"] = generate_image_caption(note.pop("image"))
        analysis = synthesize_video_analysis(
            metadata["filename"],
            video_meta,
            frame_notes,
            transcript_data,
            question=question,
        )

    index_result = {"status": "skipped", "chunks": 0, "document_id": None}
    if index_in_chroma:
        docs = [
            Document(
                page_content=(
                    f"Video File: {metadata['filename']} (Duration {video_meta['duration_label']}, "
                    f"{len(frame_notes)} sampled frames)\nMultimodal Summary:\n{analysis}"
                ),
                metadata={
                    "source": f"media/video/{metadata['filename']}",
                    "timestamp": "00:00",
                },
            )
        ]
        for note in frame_notes:
            if note.get("ocr_text") or (note.get("caption") and not cloud_res):
                docs.append(
                    Document(
                        page_content=(
                            f"Video File: {metadata['filename']} [Frame {note['timestamp']}]\n"
                            f"Visual Caption: {note['caption']}\n"
                            f"Visible OCR Text: {note['ocr_text'] or 'None'}"
                        ),
                        metadata={
                            "source": f"media/video/{metadata['filename']}",
                            "timestamp": note["timestamp"],
                        },
                    )
                )

        if transcript_data:
            for seg in transcript_data.get("segments") or []:
                docs.append(
                    Document(
                        page_content=f"Video Audio [{seg['timestamp']}]: {seg['text']}",
                        metadata={
                            "source": f"media/video/{metadata['filename']}",
                            "timestamp": seg["timestamp"],
                        },
                    )
                )
            if not transcript_data.get("segments") and transcript_data.get("text"):
                docs.append(
                    Document(
                        page_content=f"Video Audio Transcript: {transcript_data['text']}",
                        metadata={
                            "source": f"media/video/{metadata['filename']}",
                            "timestamp": "00:00",
                        },
                    )
                )

        index_result = add_media_documents(
            metadata["filename"],
            raw_bytes,
            docs,
            media_type="video",
        )

    return {
        "filename": metadata["filename"],
        "metadata": {
            **metadata,
            "width": video_meta["width"],
            "height": video_meta["height"],
            "fps": round(video_meta["fps"], 2),
            "total_frames": video_meta["total_frames"],
            "duration_label": video_meta["duration_label"],
            "sampled_frames": len(frame_notes),
        },
        "vision_provider": used_vision,
        "audio_status": audio_status,
        "transcript": (transcript_data or {}).get("text", ""),
        "segments": (transcript_data or {}).get("segments", []),
        "frame_notes": frame_notes,
        "analysis": analysis,
        "index_status": index_result["status"],
        "chunks": index_result["chunks"],
        "document_id": index_result["document_id"],
    }
