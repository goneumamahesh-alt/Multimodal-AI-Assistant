"""Modular cloud & local provider adapters for Vision, Audio STT, and Video frames."""

import base64
import os
import requests
from dotenv import load_dotenv


load_dotenv()

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_OPENAI_VISION_MODEL = "gpt-4o-mini"
DEFAULT_OPENAI_STT_MODEL = "gpt-4o-mini-transcribe"
HTTP_TIMEOUT_SECONDS = 60


def get_provider_status():
    """Return non-secret availability flags for configured AI providers."""
    return {
        "groq_configured": bool(os.getenv("GROQ_API_KEY", "").strip()),
        "openai_configured": bool(os.getenv("OPENAI_API_KEY", "").strip()),
        "gemini_configured": bool(os.getenv("GEMINI_API_KEY", "").strip()),
        "gemini_model": os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL,
        "openai_vision_model": (
            os.getenv("OPENAI_VISION_MODEL", DEFAULT_OPENAI_VISION_MODEL).strip()
            or DEFAULT_OPENAI_VISION_MODEL
        ),
        "openai_stt_model": (
            os.getenv("OPENAI_STT_MODEL", DEFAULT_OPENAI_STT_MODEL).strip()
            or DEFAULT_OPENAI_STT_MODEL
        ),
    }


def _image_mime_type(ext):
    cleaned = ext.lower().lstrip(".")
    if cleaned in ("jpg", "jpeg"):
        return "image/jpeg"
    if cleaned in ("png", "webp"):
        return f"image/{cleaned}"
    return "image/png"


def _audio_mime_type(ext):
    cleaned = ext.lower().lstrip(".")
    return {
        "wav": "audio/wav",
        "mp3": "audio/mp3",
        "m4a": "audio/mp4",
    }.get(cleaned, "audio/mpeg")


def analyze_images_with_gemini(images, prompt, model=None):
    """Send one or more (raw_bytes, ext) images with a prompt to Gemini generateContent."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise ValueError("GEMINI_API_KEY is not configured.")

    model_id = model or os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    parts = [{"text": prompt}]
    for raw_bytes, ext in images:
        parts.append({
            "inline_data": {
                "mime_type": _image_mime_type(ext),
                "data": base64.b64encode(raw_bytes).decode("ascii"),
            }
        })

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent"
    resp = requests.post(
        url,
        params={"key": api_key},
        json={
            "contents": [{"parts": parts}],
            "generationConfig": {"temperature": 0},
        },
        timeout=HTTP_TIMEOUT_SECONDS,
    )
    if resp.status_code >= 400:
        raise RuntimeError(f"Gemini Vision API error ({resp.status_code}): {resp.text[:240]}")

    data = resp.json()
    candidates = data.get("candidates") or []
    if not candidates:
        raise RuntimeError("Gemini Vision API returned no candidates.")
    text_parts = [
        p.get("text", "")
        for p in candidates[0].get("content", {}).get("parts", [])
        if p.get("text") and not p.get("thought")
    ]
    result = "\n".join(text_parts).strip()
    if not result:
        raise RuntimeError("Gemini Vision API returned an empty response.")
    return {"provider": f"Gemini ({model_id})", "text": result}


def analyze_images_with_openai(images, prompt, model=None):
    """Send one or more (raw_bytes, ext) images with a prompt to OpenAI Vision."""
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise ValueError("OPENAI_API_KEY is not configured.")

    model_id = (
        model
        or os.getenv("OPENAI_VISION_MODEL", DEFAULT_OPENAI_VISION_MODEL).strip()
        or DEFAULT_OPENAI_VISION_MODEL
    )
    content = [{"type": "text", "text": prompt}]
    for raw_bytes, ext in images:
        mime = _image_mime_type(ext)
        b64 = base64.b64encode(raw_bytes).decode("ascii")
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:{mime};base64,{b64}"},
        })

    resp = requests.post(
        "https://api.openai.com/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": model_id,
            "messages": [{"role": "user", "content": content}],
            "temperature": 0,
        },
        timeout=HTTP_TIMEOUT_SECONDS,
    )
    if resp.status_code >= 400:
        raise RuntimeError(f"OpenAI Vision API error ({resp.status_code}): {resp.text[:240]}")

    data = resp.json()
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError("OpenAI Vision API returned no choices.")
    text = (choices[0].get("message", {}).get("content") or "").strip()
    if not text:
        raise RuntimeError("OpenAI Vision API returned an empty response.")
    return {"provider": f"OpenAI ({model_id})", "text": text}


def transcribe_audio_with_openai(filename, raw_bytes, model=None):
    """Transcribe audio bytes using OpenAI Audio Transcriptions API."""
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise ValueError("OPENAI_API_KEY is not configured.")

    model_id = (
        model
        or os.getenv("OPENAI_STT_MODEL", DEFAULT_OPENAI_STT_MODEL).strip()
        or DEFAULT_OPENAI_STT_MODEL
    )
    resp = requests.post(
        "https://api.openai.com/v1/audio/transcriptions",
        headers={"Authorization": f"Bearer {api_key}"},
        files={"file": (filename, raw_bytes)},
        data={"model": model_id},
        timeout=HTTP_TIMEOUT_SECONDS,
    )
    if resp.status_code >= 400:
        raise RuntimeError(f"OpenAI Audio API error ({resp.status_code}): {resp.text[:240]}")

    data = resp.json()
    text = (data.get("text") or "").strip()
    return {
        "model": f"OpenAI ({model_id})",
        "text": text,
        "duration": None,
        "segments": [],
    }


def transcribe_audio_with_gemini(filename, raw_bytes, ext, model=None):
    """Transcribe audio bytes with approximate MM:SS timestamps using Gemini multimodal API."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise ValueError("GEMINI_API_KEY is not configured.")

    model_id = model or os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    b64 = base64.b64encode(raw_bytes).decode("ascii")
    mime = _audio_mime_type(ext)
    prompt = (
        f"Transcribe the spoken speech in the audio file '{filename}' verbatim. "
        "Return ONLY the spoken transcript text."
    )
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent"
    resp = requests.post(
        url,
        params={"key": api_key},
        json={
            "contents": [
                {
                    "parts": [
                        {"text": prompt},
                        {"inline_data": {"mime_type": mime, "data": b64}},
                    ]
                }
            ],
            "generationConfig": {"temperature": 0},
        },
        timeout=HTTP_TIMEOUT_SECONDS,
    )
    if resp.status_code >= 400:
        raise RuntimeError(f"Gemini Audio API error ({resp.status_code}): {resp.text[:240]}")

    data = resp.json()
    candidates = data.get("candidates") or []
    if not candidates:
        raise RuntimeError("Gemini Audio API returned no candidates.")
    text_parts = [
        p.get("text", "")
        for p in candidates[0].get("content", {}).get("parts", [])
        if p.get("text") and not p.get("thought")
    ]
    return {
        "model": f"Gemini ({model_id})",
        "text": "\n".join(text_parts).strip(),
        "duration": None,
        "segments": [],
    }
