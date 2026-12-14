"""Reusable UI components for Intelligent Document Assistant."""

import html
import streamlit as st


APP_NAME = "Multimodal AI Assistant"
APP_SUBTITLE = "AI-Powered Document & Media Intelligence Platform"
APP_TAGLINE = "One AI. Every Format. Infinite Possibilities."

NAV_ITEMS = [
    {"id": "Dashboard", "icon": "📊", "label": "Dashboard", "description": "Workspace analytics, quick actions, and indexed media overview"},
    {"id": "AI Chat", "icon": "💬", "label": "AI Chat", "description": "Multimodal RAG chat across text, PDFs, images, audio, and video"},
    {"id": "My Documents", "icon": "📚", "label": "My Documents", "description": "Manage, search, upload, and summarize indexed documents"},
    {"id": "Image Analysis", "icon": "🖼️", "label": "Image Analysis", "description": "Understand images, charts, screenshots, and extract text via OCR"},
    {"id": "Audio Analysis", "icon": "🎙️", "label": "Audio Analysis", "description": "Transcribe speech with timestamps, summarize, and ask questions"},
    {"id": "Video Analysis", "icon": "🎬", "label": "Video Analysis", "description": "Extract representative frames and audio for video intelligence"},
    {"id": "Chat History", "icon": "🕘", "label": "Chat History", "description": "Browse, search, and manage session conversations"},
    {"id": "Settings", "icon": "⚙️", "label": "Settings", "description": "Retrieval controls, model capabilities, and platform details"},
]


def format_file_size(num_bytes):
    """Format byte size into human-readable units."""
    if num_bytes is None:
        return "Size unavailable"
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024.0 or unit == "GB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024.0
    return f"{int(num_bytes)} B"


def render_brand_header():
    """Render the SaaS brand mark and tagline in the navigation sidebar."""
    st.markdown(
        f"""
        <div class="ida-brand">
            <div class="ida-brand-icon">MA</div>
            <div>
                <div class="ida-brand-title">{html.escape(APP_NAME)}</div>
                <div class="ida-brand-sub">Document &amp; Media AI</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_topbar(active_page, stats, selected_count):
    """Render the top workspace status bar."""
    nav_meta = next((item for item in NAV_ITEMS if item["id"] == active_page), NAV_ITEMS[0])
    total_docs = stats.get("total_documents", 0)
    total_chunks = stats.get("total_chunks", 0)

    st.markdown(
        f"""
        <div class="ida-topbar">
            <div class="ida-topbar-left">
                <h2>{nav_meta['icon']} {html.escape(nav_meta['label'])}</h2>
                <p>{html.escape(nav_meta['description'])}</p>
            </div>
            <div class="ida-topbar-pills">
                <span class="ida-pill ida-pill-blue">Scope: {selected_count} / {total_docs} docs</span>
                <span class="ida-pill ida-pill-violet">{total_chunks} indexed chunks</span>
                <span class="ida-pill ida-pill-green">RAG Ready</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_stat_card(label, value, caption, icon="📄", tone="blue"):
    """Render a KPI statistics card with real backend values."""
    tone_styles = {
        "blue": ("#eff6ff", "#2563eb"),
        "violet": ("#f5f3ff", "#7c3aed"),
        "green": ("#ecfdf5", "#059669"),
        "amber": ("#fffbeb", "#d97706"),
    }
    bg_color, fg_color = tone_styles.get(tone, tone_styles["blue"])

    st.markdown(
        f"""
        <div class="ida-stat-card">
            <div class="ida-stat-header">
                <span class="ida-stat-label">{html.escape(str(label))}</span>
                <span class="ida-stat-icon" style="background:{bg_color}; color:{fg_color};">{icon}</span>
            </div>
            <div class="ida-stat-value">{html.escape(str(value))}</div>
            <div class="ida-stat-caption">{html.escape(str(caption))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sources_panel(sources):
    """Render source citations and the expandable View Sources snippet panel."""
    if sources:
        seen = set()
        pills = []
        for source in sources:
            filename = source.get("filename") or "Unknown Source"
            page = source.get("page")
            timestamp = source.get("timestamp")
            media_type = source.get("media_type", "pdf")
            if page is not None:
                label = f"{filename} · p. {page}"
            elif timestamp is not None:
                label = f"{filename} · {timestamp}"
            else:
                label = filename
            if label not in seen:
                seen.add(label)
                icon = {"image": "🖼️", "audio": "🎙️", "video": "🎬"}.get(media_type, "📄")
                pills.append(
                    f'<span class="ida-pill ida-pill-blue">{icon} {html.escape(str(label))}</span>'
                )
        if pills:
            st.markdown(
                f'<div class="ida-citation-row">{"".join(pills)}</div>',
                unsafe_allow_html=True,
            )

    with st.expander("View Sources"):
        if not sources:
            st.caption("No source document chunks were retrieved for this answer.")
            return

        for index, source in enumerate(sources, start=1):
            filename = source.get("filename") or "Filename unavailable in metadata"
            page = source.get("page")
            timestamp = source.get("timestamp")
            media_type = source.get("media_type")
            if page is not None:
                loc_text = f"Page {page}"
            elif timestamp is not None:
                loc_text = f"Timestamp {timestamp}"
            else:
                loc_text = f"{media_type.upper()} source" if media_type else "Metadata unavailable"
            snippet = html.escape(source.get("text", ""))
            st.markdown(
                f"""
                <div class="ida-result-card">
                    <div class="ida-result-header">
                        <span class="ida-result-title">{index}. {html.escape(str(filename))}</span>
                        <span class="ida-pill ida-pill-violet">{html.escape(loc_text)}</span>
                    </div>
                    <div class="ida-snippet">{snippet}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_document_card(doc, is_selected=False):
    """Render a document library card using real ChromaDB & file metadata."""
    card_class = "ida-doc-card ida-doc-card-selected" if is_selected else "ida-doc-card"
    filename = doc.get("filename") or "Unknown PDF"
    title = doc.get("title")
    origin_label = "Uploaded PDF" if doc.get("origin") == "uploaded" else "Pre-indexed PDF"
    origin_pill = "ida-pill-violet" if doc.get("origin") == "uploaded" else "ida-pill-blue"
    pages = doc.get("total_pages")
    page_label = f"{pages} pages" if pages is not None else "Page count unavailable"
    chunks = doc.get("chunks", 0)
    size_label = format_file_size(doc.get("file_size_bytes"))
    modified_at = doc.get("modified_at")
    modified_label = modified_at.strftime("%Y-%m-%d %H:%M") if modified_at else "Date unavailable"
    selected_badge = (
        '<span class="ida-pill ida-pill-blue">✓ Active in Scope</span>'
        if is_selected
        else '<span class="ida-pill">Not in Scope</span>'
    )
    title_html = (
        f'<div class="ida-doc-meta">Title: {html.escape(str(title))}</div>'
        if title and title != filename
        else ""
    )

    media_type = doc.get("media_type", "pdf")
    media_icon = {"image": "🖼️", "audio": "🎙️", "video": "🎬"}.get(media_type, "📄")
    media_badge = f'<span class="ida-pill ida-pill-blue">{media_icon} {html.escape(media_type.upper())}</span>'

    st.markdown(
        f"""
        <div class="{card_class}">
            <div class="ida-doc-top">
                <div>
                    <div class="ida-doc-name">{media_icon} {html.escape(str(filename))}</div>
                    {title_html}
                    <div class="ida-doc-meta">{html.escape(page_label)} • {chunks} chunks • {html.escape(size_label)} • Updated {html.escape(modified_label)}</div>
                </div>
                <span class="ida-pill ida-pill-green">● Indexed</span>
            </div>
            <div class="ida-doc-badges">
                {media_badge}
                <span class="ida-pill {origin_pill}">{html.escape(origin_label)}</span>
                {selected_badge}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_empty_state(icon, title, description):
    """Render a clean minimalist empty state panel."""
    st.markdown(
        f"""
        <div class="ida-empty">
            <div class="ida-empty-icon">{icon}</div>
            <div class="ida-empty-title">{html.escape(title)}</div>
            <div class="ida-empty-desc">{html.escape(description)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_footer():
    """Render the branded SaaS application footer."""
    st.markdown(
        f"""
        <div class="ida-footer">
            <strong>{html.escape(APP_NAME)}</strong> • {html.escape(APP_SUBTITLE)}<br>
            {html.escape(APP_TAGLINE)}
        </div>
        """,
        unsafe_allow_html=True,
    )
