"""Page views for Multimodal AI Assistant."""

import html
import streamlit as st

from src.rag_chain import ask_question, chat_conversational, summarize_document
from src.retrieval import search_documents
from src.ui.components import (
    APP_NAME,
    APP_SUBTITLE,
    APP_TAGLINE,
    render_document_card,
    render_empty_state,
    render_sources_panel,
    render_stat_card,
)
from src.vector_store import add_uploaded_pdf


def build_document_labels(document_details):
    """Build unambiguous display labels for indexed documents."""
    filename_counts = {}
    for document in document_details:
        name = document["filename"]
        filename_counts[name] = filename_counts.get(name, 0) + 1

    labels = {}
    for document in document_details:
        label = document["filename"]
        if filename_counts[label] > 1:
            label = f"{label} ({document['id'][-8:]})"
        labels[document["id"]] = label
    return labels


def _render_scope_selector(document_details, widget_key, label="Active documents in context"):
    """Render a synchronized document scope selector backed by doc_scope_ids."""
    if not document_details:
        return []

    document_ids = [doc["id"] for doc in document_details]
    labels = build_document_labels(document_details)
    current_scope = [
        doc_id for doc_id in st.session_state.doc_scope_ids if doc_id in document_ids
    ]

    selected = st.multiselect(
        label,
        options=document_ids,
        default=current_scope,
        format_func=lambda doc_id: labels[doc_id],
        key=widget_key,
    )
    st.session_state.doc_scope_ids = selected
    return selected


def _ingest_uploaded_pdfs(uploaded_files, max_upload_mb):
    """Process uploaded PDFs sequentially through the RAG ingestion pipeline."""
    if not uploaded_files:
        return

    max_bytes = max_upload_mb * 1024 * 1024
    progress_bar = st.progress(0, text="Starting PDF ingestion...")
    total = len(uploaded_files)
    added_count = 0

    for index, uploaded_pdf in enumerate(uploaded_files, start=1):
        with st.status(f"Processing {uploaded_pdf.name} ({index}/{total})...", expanded=True) as status:
            try:
                raw_bytes = uploaded_pdf.getvalue()
                if len(raw_bytes) > max_bytes:
                    raise ValueError(
                        f"File exceeds the configured {max_upload_mb} MB upload limit."
                    )
                result = add_uploaded_pdf(uploaded_pdf.name, raw_bytes)
                if result["status"] == "added":
                    added_count += 1
                    st.success(
                        f"Indexed **{result['filename']}** ({result['chunks']} chunks added to ChromaDB)."
                    )
                    status.update(label=f"Indexed {result['filename']}", state="complete")
                else:
                    st.info(
                        f"**{result['filename']}** is already indexed (duplicate SHA-256 content skipped)."
                    )
                    status.update(label=f"Already indexed: {result['filename']}", state="complete")
            except Exception as exc:
                st.error(f"Could not process **{uploaded_pdf.name}**: {exc}")
                status.update(label=f"Failed: {uploaded_pdf.name}", state="error")

        progress_bar.progress(index / total, text=f"Processed {index} of {total} PDF(s)")

    if added_count > 0:
        st.session_state.doc_scope_ids_needs_sync = True


def _navigate_to(page_name):
    st.session_state.active_page = page_name
    st.rerun()


def render_dashboard(stats, messages):
    """Render the Dashboard view with real workspace metrics and quick actions."""
    st.markdown(
        f"""
        <div class="ida-hero">
            <span class="ida-hero-badge">{html.escape(APP_SUBTITLE)}</span>
            <h1>Welcome to {html.escape(APP_NAME)}</h1>
            <p class="ida-hero-subtitle">Understand, search, summarize, and converse across documents and media with grounded AI.</p>
            <p class="ida-hero-tagline">“{html.escape(APP_TAGLINE)}”</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    questions_asked = sum(1 for msg in messages if msg.get("role") == "user")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_stat_card(
            "Indexed Items",
            stats["total_documents"],
            "Documents & media in ChromaDB",
            icon="📚",
            tone="blue",
        )
    with col2:
        total_pages = stats["total_pages"]
        render_stat_card(
            "Total PDF Pages",
            total_pages if total_pages > 0 else "N/A",
            "Extracted across indexed PDFs",
            icon="📄",
            tone="violet",
        )
    with col3:
        render_stat_card(
            "Vector Chunks",
            stats["total_chunks"],
            "Embedded with all-MiniLM-L6-v2",
            icon="⚡",
            tone="amber",
        )
    with col4:
        render_stat_card(
            "Questions Asked",
            questions_asked,
            "Asked in current session",
            icon="💬",
            tone="green",
        )

    st.markdown("<div style='height: 0.9rem'></div>", unsafe_allow_html=True)

    st.markdown(
        """
        <div class="ida-card">
            <div class="ida-card-title">Quick Actions</div>
            <div class="ida-card-subtitle">Launch a multimodal workflow directly.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    qa1, qa2, qa3, qa4, qa5 = st.columns(5)
    with qa1:
        if st.button("💬 AI Chat", use_container_width=True, type="primary"):
            _navigate_to("AI Chat")
    with qa2:
        if st.button("📚 My Documents", use_container_width=True):
            _navigate_to("My Documents")
    with qa3:
        if st.button("🖼️ Image Analysis", use_container_width=True):
            _navigate_to("Image Analysis")
    with qa4:
        if st.button("🎙️ Audio Analysis", use_container_width=True):
            _navigate_to("Audio Analysis")
    with qa5:
        if st.button("🎬 Video Analysis", use_container_width=True):
            _navigate_to("Video Analysis")

    st.markdown("<div style='height: 0.9rem'></div>", unsafe_allow_html=True)

    left_col, right_col = st.columns(2)

    with left_col:
        st.markdown(
            """
            <div class="ida-card">
                <div class="ida-card-title">Recently Indexed Knowledge</div>
                <div class="ida-card-subtitle">Live entries stored in ChromaDB.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        recent_docs = stats.get("recent_documents", [])[:5]
        if not recent_docs:
            render_empty_state(
                "📂",
                "No items indexed yet",
                "Upload PDFs from My Documents or AI Chat to populate your knowledge base.",
            )
        else:
            for doc in recent_docs:
                pages = doc.get("total_pages")
                page_txt = f"{pages} pages" if pages is not None else doc.get("media_type", "pdf").upper()
                modified = doc.get("modified_at")
                date_txt = modified.strftime("%Y-%m-%d %H:%M") if modified else "Date unavailable"
                st.markdown(
                    f"""
                    <div class="ida-doc-card">
                        <div class="ida-doc-top">
                            <div>
                                <div class="ida-doc-name">📄 {html.escape(doc['filename'])}</div>
                                <div class="ida-doc-meta">{html.escape(page_txt)} • {doc['chunks']} chunks • {html.escape(date_txt)}</div>
                            </div>
                            <span class="ida-pill ida-pill-blue">{html.escape(doc.get('media_type', 'pdf').upper())}</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    with right_col:
        st.markdown(
            """
            <div class="ida-card">
                <div class="ida-card-title">Recent Conversations</div>
                <div class="ida-card-subtitle">Active session turns.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if not messages:
            render_empty_state(
                "💬",
                "No conversations yet",
                "Open AI Chat to ask questions across your documents or start a general conversation.",
            )
        else:
            for msg in messages[-4:]:
                role_label = "You" if msg["role"] == "user" else "Assistant"
                pill_cls = "ida-pill-blue" if msg["role"] == "user" else "ida-pill-violet"
                preview = msg["content"][:180] + ("..." if len(msg["content"]) > 180 else "")
                st.markdown(
                    f"""
                    <div class="ida-doc-card">
                        <div class="ida-doc-top">
                            <span class="ida-pill {pill_cls}">{role_label}</span>
                        </div>
                        <div class="ida-doc-meta" style="color:#1e293b; font-size:0.86rem;">{html.escape(preview)}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


def render_chat(document_details, top_k, max_upload_mb):
    """Render the Multimodal AI Chat workspace across PDF, Image, Audio, Video, and Text."""
    top_left, top_mid, top_right = st.columns([3, 2, 1])
    with top_left:
        selected_ids = _render_scope_selector(
            document_details,
            widget_key="chat_scope_selector",
            label="Active knowledge context",
        )
    with top_mid:
        chat_mode = st.selectbox(
            "Chat mode",
            options=["RAG Knowledge QA", "General Conversation"],
            key="chat_mode_selector",
            help="RAG Knowledge QA grounds answers strictly in selected sources with citations.",
        )
    with top_right:
        st.markdown("<div style='height: 1.7rem'></div>", unsafe_allow_html=True)
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    selected_media_types = None
    if chat_mode == "RAG Knowledge QA":
        selected_media_types = st.multiselect(
            "Filter by media type",
            options=["pdf", "image", "audio", "video"],
            default=["pdf", "image", "audio", "video"],
            format_func=lambda m: {"pdf": "📄 PDF", "image": "🖼️ Image", "audio": "🎙️ Audio", "video": "🎬 Video"}[m],
            key="chat_media_type_filter",
        )

    with st.expander("📎 Attach PDF, Image, Audio, or Video directly in chat", expanded=False):
        tab_pdf, tab_img, tab_aud, tab_vid = st.tabs(["📄 PDFs", "🖼️ Image", "🎙️ Audio", "🎬 Video"])

        with tab_pdf:
            inline_pdfs = st.file_uploader(
                f"Upload PDFs (max {max_upload_mb} MB each)",
                type=["pdf"],
                accept_multiple_files=True,
                key="chat_inline_pdf_uploader",
            )
            if inline_pdfs and st.button("Index Attached PDFs", type="primary", key="chat_index_pdfs_btn"):
                _ingest_uploaded_pdfs(inline_pdfs, max_upload_mb)
                st.rerun()

        with tab_img:
            inline_img = st.file_uploader(
                "Upload Image (JPG, JPEG, PNG, WEBP)",
                type=["jpg", "jpeg", "png", "webp"],
                key="chat_inline_img_uploader",
            )
            if inline_img is not None:
                img_bytes = inline_img.getvalue()
                st.image(img_bytes, caption=inline_img.name, width=320)
                if st.button("Analyze & Add Image to Chat Context", type="primary", key="chat_index_img_btn"):
                    from src.media.image_processor import analyze_image

                    try:
                        with st.spinner(f"Processing image {inline_img.name}..."):
                            res = analyze_image(
                                inline_img.name,
                                img_bytes,
                                max_bytes=max_upload_mb * 1024 * 1024,
                                index_in_chroma=True,
                                vision_provider=st.session_state.get("vision_provider", "auto"),
                            )
                        st.session_state.last_image_result = res
                        st.session_state.doc_scope_ids_needs_sync = True
                        st.success(f"Added {res['filename']} to chat context ({res['index_status']}).")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Could not process image: {exc}")

        with tab_aud:
            inline_aud = st.file_uploader(
                "Upload Audio (WAV, MP3, M4A — max 25 MB for Groq Whisper)",
                type=["wav", "mp3", "m4a"],
                key="chat_inline_aud_uploader",
            )
            if inline_aud is not None:
                aud_bytes = inline_aud.getvalue()
                st.audio(aud_bytes)
                if st.button("Transcribe & Add Audio to Chat Context", type="primary", key="chat_index_aud_btn"):
                    from src.media.audio_processor import analyze_audio

                    try:
                        with st.spinner(f"Transcribing {inline_aud.name}..."):
                            res = analyze_audio(
                                inline_aud.name,
                                aud_bytes,
                                max_bytes=max_upload_mb * 1024 * 1024,
                                index_in_chroma=True,
                                stt_provider=st.session_state.get("stt_provider", "auto"),
                            )
                        st.session_state.last_audio_result = res
                        st.session_state.doc_scope_ids_needs_sync = True
                        st.success(f"Added {res['filename']} to chat context ({res['index_status']}).")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Could not transcribe audio: {exc}")

        with tab_vid:
            inline_vid = st.file_uploader(
                f"Upload Video (MP4 — max {max_upload_mb} MB)",
                type=["mp4"],
                key="chat_inline_vid_uploader",
            )
            if inline_vid is not None:
                vid_bytes = inline_vid.getvalue()
                st.video(vid_bytes)
                if st.button("Analyze & Add Video to Chat Context", type="primary", key="chat_index_vid_btn"):
                    from src.media.video_processor import analyze_video

                    try:
                        with st.spinner(f"Extracting frames & audio from {inline_vid.name}..."):
                            res = analyze_video(
                                inline_vid.name,
                                vid_bytes,
                                max_bytes=max_upload_mb * 1024 * 1024,
                                index_in_chroma=True,
                                vision_provider=st.session_state.get("vision_provider", "auto"),
                                stt_provider=st.session_state.get("stt_provider", "auto"),
                            )
                        st.session_state.last_video_result = res
                        st.session_state.doc_scope_ids_needs_sync = True
                        st.success(f"Added {res['filename']} to chat context ({res['index_status']}).")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Could not analyze video: {exc}")

    if chat_mode == "RAG Knowledge QA":
        if not document_details:
            st.info("No items indexed yet. Attach a PDF, Image, Audio, or Video above, or switch to General Conversation.")
        elif not selected_ids:
            st.warning("Select at least one document or media item in context above for RAG retrieval.")
        else:
            labels = build_document_labels(document_details)
            active_names = [labels[doc_id] for doc_id in selected_ids if doc_id in labels]
            st.caption("Context active: " + ", ".join(active_names))

    if not st.session_state.messages:
        render_empty_state(
            "✨",
            "Start a multimodal conversation",
            "Ask follow-up questions across indexed PDFs, images, audio transcripts, and video analyses with verifiable citations.",
        )
        st.markdown("#### Suggested Prompts")
        suggestions = [
            "What is inheritance in Java?",
            "Explain polymorphism and its types.",
            "What text or objects were detected in my uploaded image?",
            "Summarize the key points from my uploaded audio or video.",
        ]
        s_col1, s_col2 = st.columns(2)
        for idx, prompt_text in enumerate(suggestions):
            with (s_col1 if idx % 2 == 0 else s_col2):
                if st.button(f"💡 {prompt_text}", key=f"suggest_{idx}", use_container_width=True):
                    st.session_state.messages.append({"role": "user", "content": prompt_text})
                    st.rerun()

    for message in st.session_state.messages:
        avatar = "👤" if message["role"] == "user" else "🤖"
        with st.chat_message(message["role"], avatar=avatar):
            st.markdown(message["content"])
            if message["role"] == "assistant" and message.get("sources"):
                render_sources_panel(message["sources"])
            elif message["role"] == "assistant" and message.get("mode") == "RAG Knowledge QA":
                render_sources_panel([])

    if st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
        prior_history = st.session_state.messages[:-1]
        last_question = st.session_state.messages[-1]["content"]
        with st.chat_message("assistant", avatar="🤖"):
            try:
                with st.spinner("Thinking and retrieving grounded multimodal context..."):
                    if chat_mode == "RAG Knowledge QA":
                        effective_media = (
                            selected_media_types
                            if selected_media_types and len(selected_media_types) < 4
                            else None
                        )
                        if selected_media_types == []:
                            result = {"answer": "Select at least one media type filter above.", "sources": []}
                        else:
                            result = ask_question(
                                last_question,
                                selected_documents=selected_ids,
                                top_k=top_k,
                                chat_history=prior_history,
                                media_types=effective_media,
                            )
                    else:
                        result = chat_conversational(
                            last_question,
                            chat_history=prior_history,
                        )
                st.markdown(result["answer"])
                if chat_mode == "RAG Knowledge QA":
                    render_sources_panel(result["sources"])
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": result["answer"],
                        "sources": result["sources"],
                        "mode": chat_mode,
                    }
                )
            except Exception as exc:
                st.error(f"Could not generate an answer: {exc}")

    question = st.chat_input("Ask a question across your PDFs, images, audio, and video...")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        st.rerun()


def render_documents(document_details, top_k, max_upload_mb):
    """Render My Documents: upload PDFs, browse cards, summarize, and semantic search."""
    tab_library, tab_search = st.tabs(["📚 Document Library & Upload", "🔍 Semantic Chunk Search"])

    with tab_library:
        st.markdown(
            f"""
            <div class="ida-card">
                <div class="ida-card-title">Upload PDF Documents</div>
                <div class="ida-card-subtitle">
                    Upload one or more PDF files (up to {max_upload_mb} MB each). Files are extracted with PyPDF,
                    split into 500-character chunks, embedded with <code>all-MiniLM-L6-v2</code>, and deduplicated via SHA-256.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        uploaded_pdfs = st.file_uploader(
            "Drag and drop PDF files here or browse",
            type=["pdf"],
            accept_multiple_files=True,
            key="library_pdf_uploader",
        )
        if uploaded_pdfs and st.button("🚀 Process & Index PDFs", type="primary", key="process_library_uploads"):
            _ingest_uploaded_pdfs(uploaded_pdfs, max_upload_mb)
            st.rerun()

        if not document_details:
            render_empty_state(
                "📚",
                "Your document library is empty",
                "Upload one or more PDF files above to get started.",
            )
        else:
            filter_col, scope_col = st.columns([1, 2])
            with filter_col:
                doc_filter = st.text_input(
                    "Filter by filename or title",
                    placeholder="Search documents...",
                    key="doc_library_filter",
                )
            with scope_col:
                selected_ids = _render_scope_selector(
                    document_details,
                    widget_key="docs_scope_selector",
                    label="Selected documents for AI Chat & Search",
                )

            query_lower = doc_filter.strip().lower()
            filtered_docs = [
                doc
                for doc in document_details
                if not query_lower
                or query_lower in doc["filename"].lower()
                or (doc.get("title") and query_lower in doc["title"].lower())
            ]
            st.caption(f"Showing {len(filtered_docs)} of {len(document_details)} indexed item(s).")

            if not filtered_docs:
                render_empty_state("🔎", "No matching documents", "Try adjusting your filter.")
            else:
                col_a, col_b = st.columns(2)
                for idx, doc in enumerate(filtered_docs):
                    with (col_a if idx % 2 == 0 else col_b):
                        render_document_card(doc, is_selected=(doc["id"] in selected_ids))
                        if st.button(
                            f"📝 Summarize {doc['filename']}",
                            key=f"summarize_{doc['id']}",
                            use_container_width=True,
                        ):
                            try:
                                with st.spinner(f"Summarizing {doc['filename']}..."):
                                    summary_res = summarize_document(doc["id"])
                                st.session_state.doc_summary = summary_res
                            except Exception as exc:
                                st.error(f"Could not summarize {doc['filename']}: {exc}")

            if st.session_state.get("doc_summary"):
                s = st.session_state.doc_summary
                st.markdown(
                    f"""
                    <div class="ida-card" style="margin-top:1rem;">
                        <div class="ida-card-title">📝 Summary: {html.escape(s['filename'])}</div>
                        <div class="ida-card-subtitle">Generated from {s['chunks_used']} indexed excerpt(s)</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.markdown(s["summary"])

    with tab_search:
        if not document_details:
            render_empty_state("🔍", "No documents to search", "Upload and index a PDF first.")
            return

        with st.form("semantic_search_form", clear_on_submit=False):
            q_col, k_col = st.columns([4, 1])
            with q_col:
                query = st.text_input(
                    "Semantic search query",
                    value=st.session_state.last_search_query,
                    placeholder="e.g., polymorphism, method overriding, exception handling...",
                )
            with k_col:
                result_k = st.number_input("Max results", min_value=1, max_value=20, value=top_k, step=1)

            selected_ids = _render_scope_selector(
                document_details,
                widget_key="search_scope_selector",
                label="Search within",
            )
            submitted = st.form_submit_button("🔍 Search ChromaDB", type="primary")

        if submitted:
            if not query.strip():
                st.warning("Enter a search query.")
            elif not selected_ids:
                st.warning("Select at least one document.")
            else:
                try:
                    with st.spinner("Searching vector index..."):
                        st.session_state.last_search_results = search_documents(
                            query,
                            top_k=int(result_k),
                            selected_documents=selected_ids,
                        )
                    st.session_state.last_search_query = query
                except Exception as exc:
                    st.error(f"Search failed: {exc}")

        results = st.session_state.last_search_results
        if st.session_state.last_search_query:
            if not results:
                render_empty_state("🔎", "No matching passages found", "Try broadening your query.")
            else:
                st.caption(f"Showing {len(results)} result(s) for \"{st.session_state.last_search_query}\".")
                for idx, item in enumerate(results, start=1):
                    page_txt = f"Page {item['page']}" if item.get("page") is not None else "Page unavailable"
                    score = item.get("score")
                    score_badge = (
                        f'<span class="ida-pill ida-pill-green">Relevance: {score:.3f}</span>'
                        if score is not None
                        else ""
                    )
                    st.markdown(
                        f"""
                        <div class="ida-result-card">
                            <div class="ida-result-header">
                                <span class="ida-result-title">{idx}. 📄 {html.escape(item['filename'])}</span>
                                <div style="display:flex; gap:0.4rem; flex-wrap:wrap;">
                                    <span class="ida-pill ida-pill-violet">{html.escape(page_txt)}</span>
                                    {score_badge}
                                </div>
                            </div>
                            <div class="ida-snippet">{html.escape(item['text'])}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )


def render_image_analysis(max_upload_mb=200):
    """Render Image Analysis with Cloud/Local Vision, RapidOCR, and ChromaDB indexing."""
    from src.media.image_processor import analyze_image

    st.markdown(
        f"""
        <div class="ida-card">
            <div class="ida-card-title">Image Understanding &amp; OCR</div>
            <div class="ida-card-subtitle">
                Upload JPG, JPEG, PNG, or WEBP images (up to {max_upload_mb} MB). Images are analyzed via
                Gemini Vision (<code>gemini-3.5-flash-lite</code>) or OpenAI Vision (<code>gpt-4o-mini</code>) with
                <code>RapidOCR</code> text extraction (local BLIP fallback), and optionally indexed into ChromaDB.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    uploaded_img = st.file_uploader(
        "Upload an image (JPG, JPEG, PNG, WEBP)",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=False,
        key="image_analysis_uploader",
    )

    if uploaded_img is not None:
        raw_bytes = uploaded_img.getvalue()
        col_preview, col_controls = st.columns([1, 1])
        with col_preview:
            st.image(raw_bytes, caption=uploaded_img.name, use_container_width=True)
        with col_controls:
            provider_choice = st.selectbox(
                "Vision provider",
                options=["auto", "gemini", "openai", "local"],
                index=["auto", "gemini", "openai", "local"].index(
                    st.session_state.get("vision_provider", "auto")
                ),
                format_func=lambda p: {
                    "auto": "Auto (Gemini -> OpenAI -> Local BLIP)",
                    "gemini": "Gemini Vision (gemini-3.5-flash-lite)",
                    "openai": "OpenAI Vision (gpt-4o-mini)",
                    "local": "Local BLIP + RapidOCR + Groq",
                }[p],
                key="image_provider_select",
            )
            image_question = st.text_input(
                "Question about this image (leave blank for full description & summary)",
                placeholder="e.g., What is shown in this image? Summarize the chart or text.",
                key="image_question_input",
            )
            index_flag = st.checkbox(
                "Index image description & OCR text into ChromaDB",
                value=True,
                key="image_index_checkbox",
            )
            if st.button("🔍 Analyze Image", type="primary", use_container_width=True):
                try:
                    with st.spinner("Running Vision analysis and OCR text extraction..."):
                        result = analyze_image(
                            uploaded_img.name,
                            raw_bytes,
                            question=image_question.strip() or None,
                            max_bytes=max_upload_mb * 1024 * 1024,
                            index_in_chroma=index_flag,
                            vision_provider=provider_choice,
                        )
                    st.session_state.last_image_result = result
                    if result["index_status"] == "added":
                        st.session_state.doc_scope_ids_needs_sync = True
                except Exception as exc:
                    st.error(f"Image analysis failed: {exc}")

    res = st.session_state.get("last_image_result")
    if res:
        meta = res["metadata"]
        status_pill = {
            "added": f"Indexed ({res['chunks']} chunks)",
            "duplicate": "Already indexed in ChromaDB",
            "skipped": "Not indexed",
        }.get(res["index_status"], res["index_status"])

        st.markdown(
            f"""
            <div class="ida-card">
                <div class="ida-result-header">
                    <span class="ida-card-title">🖼️ {html.escape(res['filename'])}</span>
                    <div style="display:flex; gap:0.4rem; flex-wrap:wrap;">
                        <span class="ida-pill ida-pill-blue">{meta['width']}×{meta['height']} {html.escape(meta['format'])}</span>
                        <span class="ida-pill ida-pill-violet">{html.escape(res.get('vision_provider', 'Vision'))}</span>
                        <span class="ida-pill ida-pill-green">{html.escape(status_pill)}</span>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("#### AI Image Analysis")
        st.markdown(res["analysis"])

        c1, c2 = st.columns(2)
        with c1:
            with st.expander("👁️ Visual Caption / Summary", expanded=True):
                st.write(res["caption"] or "No caption generated.")
        with c2:
            with st.expander("🔤 Extracted OCR Text", expanded=True):
                if res["ocr_text"]:
                    st.text(res["ocr_text"])
                else:
                    st.caption("No readable text detected by OCR.")
    elif uploaded_img is None:
        render_empty_state(
            "🖼️",
            "No image uploaded yet",
            "Upload a screenshot, diagram, chart, or photo above to extract text and analyze its contents.",
        )


def render_audio_analysis(max_upload_mb=200):
    """Render Audio Analysis with Groq Whisper / Gemini / OpenAI transcription and Q&A."""
    from src.media.audio_processor import MAX_AUDIO_API_BYTES, analyze_audio, format_timestamp

    effective_mb = min(max_upload_mb, int(MAX_AUDIO_API_BYTES / (1024 * 1024)))
    st.markdown(
        f"""
        <div class="ida-card">
            <div class="ida-card-title">Audio Transcription &amp; Intelligence</div>
            <div class="ida-card-subtitle">
                Upload WAV, MP3, or M4A audio (up to {effective_mb} MB per file).
                Speech is transcribed via Groq Whisper (<code>whisper-large-v3-turbo</code> with timestamps),
                Gemini (<code>gemini-3.5-flash-lite</code>), or OpenAI (<code>gpt-4o-mini-transcribe</code>),
                summarized, and optionally indexed into ChromaDB.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    uploaded_audio = st.file_uploader(
        "Upload an audio file (WAV, MP3, M4A)",
        type=["wav", "mp3", "m4a"],
        accept_multiple_files=False,
        key="audio_analysis_uploader",
    )

    if uploaded_audio is not None:
        raw_bytes = uploaded_audio.getvalue()
        st.audio(raw_bytes)
        stt_choice = st.selectbox(
            "Speech-to-Text provider",
            options=["auto", "groq", "gemini", "openai"],
            index=["auto", "groq", "gemini", "openai"].index(
                st.session_state.get("stt_provider", "auto")
            ),
            format_func=lambda p: {
                "auto": "Auto (Groq Whisper w/ timestamps -> Gemini -> OpenAI)",
                "groq": "Groq Whisper (whisper-large-v3-turbo)",
                "gemini": "Gemini Audio (gemini-3.5-flash-lite)",
                "openai": "OpenAI Audio (gpt-4o-mini-transcribe)",
            }[p],
            key="audio_provider_select",
        )
        audio_question = st.text_input(
            "Question about this audio (leave blank for summary & key points)",
            placeholder="e.g., What decisions or key points were discussed?",
            key="audio_question_input",
        )
        index_flag = st.checkbox(
            "Index timestamped transcript into ChromaDB",
            value=True,
            key="audio_index_checkbox",
        )
        if st.button("🎙️ Transcribe & Analyze Audio", type="primary"):
            try:
                with st.spinner("Transcribing audio and generating summary..."):
                    result = analyze_audio(
                        uploaded_audio.name,
                        raw_bytes,
                        question=audio_question.strip() or None,
                        max_bytes=max_upload_mb * 1024 * 1024,
                        index_in_chroma=index_flag,
                        stt_provider=stt_choice,
                    )
                st.session_state.last_audio_result = result
                if result["index_status"] == "added":
                    st.session_state.doc_scope_ids_needs_sync = True
            except Exception as exc:
                st.error(f"Audio processing failed: {exc}")

    res = st.session_state.get("last_audio_result")
    if res:
        dur_label = format_timestamp(res.get("duration")) if res.get("duration") else "Unknown duration"
        status_pill = {
            "added": f"Indexed ({res['chunks']} chunks)",
            "duplicate": "Already indexed in ChromaDB",
            "skipped": "Not indexed",
        }.get(res["index_status"], res["index_status"])

        st.markdown(
            f"""
            <div class="ida-card">
                <div class="ida-result-header">
                    <span class="ida-card-title">🎙️ {html.escape(res['filename'])}</span>
                    <div style="display:flex; gap:0.4rem; flex-wrap:wrap;">
                        <span class="ida-pill ida-pill-blue">{html.escape(res['metadata']['format'])} · {html.escape(dur_label)}</span>
                        <span class="ida-pill ida-pill-violet">{html.escape(res['whisper_model'])}</span>
                        <span class="ida-pill ida-pill-green">{html.escape(status_pill)}</span>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("#### Summary & Key Points")
        st.markdown(res["analysis"])

        with st.expander("📝 Transcript", expanded=True):
            if res["segments"]:
                for seg in res["segments"]:
                    st.markdown(f"**`[{seg['timestamp']}]`** {seg['text']}")
            elif res["transcript"]:
                st.write(res["transcript"])
            else:
                st.caption("No speech detected.")
    elif uploaded_audio is None:
        render_empty_state(
            "🎙️",
            "No audio uploaded yet",
            "Upload a WAV, MP3, or M4A recording above to transcribe speech and ask questions.",
        )


def render_video_analysis(max_upload_mb=200):
    """Render Video Analysis with OpenCV frame extraction, Cloud/Local Vision, and Audio STT."""
    from src.media.video_processor import analyze_video

    st.markdown(
        f"""
        <div class="ida-card">
            <div class="ida-card-title">Video Intelligence (Frames + Audio)</div>
            <div class="ida-card-subtitle">
                Upload an MP4 video (up to {max_upload_mb} MB). Representative keyframes are sampled via OpenCV
                and analyzed with Gemini Vision / OpenAI Vision + RapidOCR, while the extracted audio track is
                transcribed via Groq Whisper / Gemini / OpenAI. Results report the exact sampled frame count.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    uploaded_video = st.file_uploader(
        "Upload an MP4 video",
        type=["mp4"],
        accept_multiple_files=False,
        key="video_analysis_uploader",
    )

    if uploaded_video is not None:
        raw_bytes = uploaded_video.getvalue()
        col_vid, col_ctrl = st.columns([1, 1])
        with col_vid:
            st.video(raw_bytes)
        with col_ctrl:
            max_frames = st.slider(
                "Representative frames to sample",
                min_value=2,
                max_value=8,
                value=5,
                key="video_max_frames_slider",
            )
            vid_vision_choice = st.selectbox(
                "Frame vision provider",
                options=["auto", "gemini", "openai", "local"],
                index=["auto", "gemini", "openai", "local"].index(
                    st.session_state.get("vision_provider", "auto")
                ),
                format_func=lambda p: {
                    "auto": "Auto (Gemini -> OpenAI -> Local BLIP)",
                    "gemini": "Gemini Vision (gemini-3.5-flash-lite)",
                    "openai": "OpenAI Vision (gpt-4o-mini)",
                    "local": "Local BLIP + Groq",
                }[p],
                key="video_vision_select",
            )
            video_question = st.text_input(
                "Question about this video (leave blank for full multimodal summary)",
                placeholder="e.g., What is shown and discussed in this video?",
                key="video_question_input",
            )
            index_flag = st.checkbox(
                "Index frame analysis, OCR & audio transcript into ChromaDB",
                value=True,
                key="video_index_checkbox",
            )
            if st.button("🎬 Analyze Video", type="primary", use_container_width=True):
                try:
                    with st.spinner("Extracting representative frames, transcribing audio, and synthesizing summary..."):
                        result = analyze_video(
                            uploaded_video.name,
                            raw_bytes,
                            question=video_question.strip() or None,
                            max_frames=max_frames,
                            max_bytes=max_upload_mb * 1024 * 1024,
                            index_in_chroma=index_flag,
                            vision_provider=vid_vision_choice,
                            stt_provider=st.session_state.get("stt_provider", "auto"),
                        )
                    st.session_state.last_video_result = result
                    if result["index_status"] == "added":
                        st.session_state.doc_scope_ids_needs_sync = True
                except Exception as exc:
                    st.error(f"Video analysis failed: {exc}")

    res = st.session_state.get("last_video_result")
    if res:
        m = res["metadata"]
        status_pill = {
            "added": f"Indexed ({res['chunks']} chunks)",
            "duplicate": "Already indexed in ChromaDB",
            "skipped": "Not indexed",
        }.get(res["index_status"], res["index_status"])

        st.markdown(
            f"""
            <div class="ida-card">
                <div class="ida-result-header">
                    <span class="ida-card-title">🎬 {html.escape(res['filename'])}</span>
                    <div style="display:flex; gap:0.4rem; flex-wrap:wrap;">
                        <span class="ida-pill ida-pill-blue">{m['width']}×{m['height']} · {html.escape(m['duration_label'])}</span>
                        <span class="ida-pill ida-pill-violet">Sampled {m['sampled_frames']} / {m['total_frames']} frames · {html.escape(res.get('vision_provider', 'Vision'))}</span>
                        <span class="ida-pill ida-pill-green">{html.escape(status_pill)}</span>
                    </div>
                </div>
                <div class="ida-doc-meta">Audio: {html.escape(res['audio_status'])} • FPS: {m['fps']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("#### Multimodal Video Summary & Analysis")
        st.markdown(res["analysis"])

        with st.expander(f"🖼️ Extracted Representative Frames ({len(res['frame_notes'])})", expanded=True):
            cols = st.columns(3)
            for idx, frame in enumerate(res["frame_notes"]):
                with cols[idx % 3]:
                    st.image(frame["png_bytes"], caption=f"Timestamp {frame['timestamp']}", use_container_width=True)
                    st.caption(f"Analysis: {frame['caption'] or 'N/A'}")
                    if frame["ocr_text"]:
                        st.caption(f"OCR: {frame['ocr_text'][:120]}")

        with st.expander("🎙️ Video Audio Transcript", expanded=False):
            if res["segments"]:
                for seg in res["segments"]:
                    st.markdown(f"**`[{seg['timestamp']}]`** {seg['text']}")
            elif res["transcript"]:
                st.write(res["transcript"])
            else:
                st.caption(res["audio_status"])
    elif uploaded_video is None:
        render_empty_state(
            "🎬",
            "No video uploaded yet",
            "Upload an MP4 video above to analyze sampled frames, extract audio, and generate a multimodal summary.",
        )


def render_chat_history(messages):
    """Render the dedicated Chat History page with search and clear actions."""
    ctrl_left, ctrl_right = st.columns([4, 1])
    with ctrl_left:
        history_filter = st.text_input(
            "Filter conversation history",
            placeholder="Search messages...",
            key="history_filter_input",
        )
    with ctrl_right:
        st.markdown("<div style='height: 1.7rem'></div>", unsafe_allow_html=True)
        if st.button("🗑️ Clear History", use_container_width=True, key="clear_history_btn"):
            st.session_state.messages = []
            st.rerun()

    if not messages:
        render_empty_state(
            "🕘",
            "No conversation history in this session",
            "Messages exchanged in AI Chat will appear here for inspection and review.",
        )
        return

    q = history_filter.strip().lower()
    filtered = [m for m in messages if not q or q in m.get("content", "").lower()]
    st.caption(f"Showing {len(filtered)} of {len(messages)} message(s) in the active browser session.")

    for idx, msg in enumerate(filtered, start=1):
        role_label = "You" if msg["role"] == "user" else "Assistant"
        pill_cls = "ida-pill-blue" if msg["role"] == "user" else "ida-pill-violet"
        st.markdown(
            f"""
            <div class="ida-doc-card">
                <div class="ida-doc-top">
                    <span class="ida-pill {pill_cls}">#{idx} · {role_label}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            render_sources_panel(msg["sources"])


def render_settings(model_info, stats, max_upload_mb):
    """Render Settings with supported controls and safe read-only pipeline metadata."""
    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            """
            <div class="ida-card">
                <div class="ida-card-title">Retrieval Configuration</div>
                <div class="ida-card-subtitle">Controls top-k chunk retrieval across AI Chat and Semantic Search.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        new_top_k = st.slider(
            "Retrieved chunks per query (top-k)",
            min_value=1,
            max_value=10,
            value=st.session_state.top_k,
            key="settings_top_k_slider",
        )
        if new_top_k != st.session_state.top_k:
            st.session_state.top_k = new_top_k
            st.success(f"Updated retrieval top-k to {new_top_k}.")

        default_vision = st.selectbox(
            "Default Vision / Video Frame Provider",
            options=["auto", "gemini", "openai", "local"],
            index=["auto", "gemini", "openai", "local"].index(
                st.session_state.get("vision_provider", "auto")
            ),
            format_func=lambda p: {
                "auto": "Auto (Gemini -> OpenAI -> Local BLIP)",
                "gemini": "Gemini Vision",
                "openai": "OpenAI Vision",
                "local": "Local BLIP + Groq",
            }[p],
            key="settings_vision_provider",
        )
        st.session_state.vision_provider = default_vision

        default_stt = st.selectbox(
            "Default Audio Transcription Provider",
            options=["auto", "groq", "gemini", "openai"],
            index=["auto", "groq", "gemini", "openai"].index(
                st.session_state.get("stt_provider", "auto")
            ),
            format_func=lambda p: {
                "auto": "Auto (Groq Whisper -> Gemini -> OpenAI)",
                "groq": "Groq Whisper",
                "gemini": "Gemini Audio",
                "openai": "OpenAI Audio",
            }[p],
            key="settings_stt_provider",
        )
        st.session_state.stt_provider = default_stt

        st.markdown(
            f"""
            <div class="ida-card" style="margin-top:1rem;">
                <div class="ida-card-title">Security &amp; Storage Limits</div>
                <div class="ida-card-subtitle">Active local workspace safeguards.</div>
                <div class="ida-sidebar-status-row"><span>Max Upload Limit</span><strong>{max_upload_mb} MB / file</strong></div>
                <div class="ida-sidebar-status-row"><span>Secrets Handling</span><strong>.env (gitignored)</strong></div>
                <div class="ida-sidebar-status-row"><span>Session History</span><strong>In-memory browser session</strong></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        groq_status = "Configured" if model_info["api_key_configured"] else "Missing"
        groq_pill = "ida-pill-green" if model_info["api_key_configured"] else "ida-pill-amber"
        openai_status = "Configured" if model_info.get("openai_configured") else "Not Configured"
        openai_pill = "ida-pill-green" if model_info.get("openai_configured") else "ida-pill-amber"
        gemini_status = "Configured" if model_info.get("gemini_configured") else "Not Configured"
        gemini_pill = "ida-pill-green" if model_info.get("gemini_configured") else "ida-pill-amber"

        st.markdown(
            f"""
            <div class="ida-card">
                <div class="ida-card-title">Model &amp; Pipeline Configuration</div>
                <div class="ida-card-subtitle">Active verified configuration (API keys are never displayed).</div>
                <div class="ida-sidebar-status-row"><span>Text / RAG LLM</span><strong>{html.escape(model_info['llm_model'])}</strong></div>
                <div class="ida-sidebar-status-row"><span>Vision Models</span><strong>{html.escape(model_info['vision_model'])}</strong></div>
                <div class="ida-sidebar-status-row"><span>OCR Engine</span><strong>{html.escape(model_info['ocr_engine'])}</strong></div>
                <div class="ida-sidebar-status-row"><span>Audio STT Models</span><strong>{html.escape(model_info['audio_stt_model'])}</strong></div>
                <div class="ida-sidebar-status-row"><span>Video Pipeline</span><strong>{html.escape(model_info['video_pipeline'])}</strong></div>
                <div class="ida-sidebar-status-row"><span>Groq API</span><span class="ida-pill {groq_pill}">{groq_status}</span></div>
                <div class="ida-sidebar-status-row"><span>OpenAI API</span><span class="ida-pill {openai_pill}">{openai_status}</span></div>
                <div class="ida-sidebar-status-row"><span>Gemini API</span><span class="ida-pill {gemini_pill}">{gemini_status}</span></div>
                <div class="ida-sidebar-status-row"><span>Embedding Model</span><strong>{html.escape(model_info['embedding_model'])}</strong></div>
                <div class="ida-sidebar-status-row"><span>Vector Store</span><strong>{html.escape(model_info['vector_store'])}</strong></div>
                <div class="ida-sidebar-status-row"><span>Chunking</span><strong>{model_info['chunk_size']} chars / {model_info['chunk_overlap']} overlap</strong></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div class="ida-card">
                <div class="ida-card-title">Application Information</div>
                <div class="ida-card-subtitle">{html.escape(APP_NAME)} — {html.escape(APP_SUBTITLE)}</div>
                <div class="ida-sidebar-status-row"><span>Indexed Items</span><strong>{stats['indexed_documents']}</strong></div>
                <div class="ida-sidebar-status-row"><span>Indexed Chunks</span><strong>{stats['total_chunks']}</strong></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
