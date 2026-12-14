"""Entry point for Multimodal AI Assistant."""

import html
import streamlit as st

from src.rag_chain import get_model_info
from src.ui.components import (
    APP_NAME,
    APP_TAGLINE,
    NAV_ITEMS,
    render_brand_header,
    render_footer,
    render_topbar,
)
from src.ui.pages import (
    render_audio_analysis,
    render_chat,
    render_chat_history,
    render_dashboard,
    render_documents,
    render_image_analysis,
    render_settings,
    render_video_analysis,
)
from src.ui.styles import inject_styles
from src.vector_store import get_knowledge_base_stats


st.set_page_config(
    page_title=APP_NAME,
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _init_session_state():
    defaults = {
        "active_page": "Dashboard",
        "messages": [],
        "doc_scope_ids": None,
        "doc_scope_ids_needs_sync": False,
        "top_k": 3,
        "last_search_query": "",
        "last_search_results": [],
        "doc_summary": None,
        "last_image_result": None,
        "last_audio_result": None,
        "last_video_result": None,
        "vision_provider": "auto",
        "stt_provider": "auto",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _sync_document_scope(document_details):
    all_ids = [doc["id"] for doc in document_details]
    if st.session_state.doc_scope_ids is None or st.session_state.doc_scope_ids_needs_sync:
        st.session_state.doc_scope_ids = list(all_ids)
        st.session_state.doc_scope_ids_needs_sync = False
    else:
        st.session_state.doc_scope_ids = [
            doc_id for doc_id in st.session_state.doc_scope_ids if doc_id in all_ids
        ]


def _get_max_upload_mb():
    try:
        configured = st.get_option("server.maxUploadSize")
        return int(configured) if configured else 200
    except Exception:
        return 200


def main():
    _init_session_state()
    inject_styles()

    try:
        stats = get_knowledge_base_stats()
    except Exception as exc:
        st.error(f"Could not connect to the ChromaDB knowledge base: {exc}")
        stats = {
            "total_documents": 0,
            "indexed_documents": 0,
            "total_pages": 0,
            "total_chunks": 0,
            "documents": [],
            "recent_documents": [],
        }

    document_details = stats["documents"]
    _sync_document_scope(document_details)
    model_info = get_model_info()
    max_upload_mb = _get_max_upload_mb()

    with st.sidebar:
        render_brand_header()
        st.markdown('<div class="ida-nav-label">Workspace</div>', unsafe_allow_html=True)

        for item in NAV_ITEMS:
            is_active = st.session_state.active_page == item["id"]
            if st.button(
                f"{item['icon']}  {item['label']}",
                key=f"nav_{item['id']}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                if not is_active:
                    st.session_state.active_page = item["id"]
                    st.rerun()

        st.markdown(
            f"""
            <div class="ida-sidebar-status">
                <div class="ida-sidebar-status-title">Workspace Status</div>
                <div class="ida-sidebar-status-row"><span>Indexed Items</span><strong>{stats['total_documents']}</strong></div>
                <div class="ida-sidebar-status-row"><span>Active Context</span><strong>{len(st.session_state.doc_scope_ids)}</strong></div>
                <div class="ida-sidebar-status-row"><span>Top-K Retrieval</span><strong>{st.session_state.top_k}</strong></div>
                <div class="ida-sidebar-status-row"><span>LLM Model</span><strong>{html.escape(model_info['llm_model'])}</strong></div>
            </div>
            <p style="font-size:0.75rem; color:#64748b; margin:0.9rem 0.2rem 0 0.2rem; line-height:1.45;">
                {html.escape(APP_TAGLINE)}
            </p>
            """,
            unsafe_allow_html=True,
        )

    active_page = st.session_state.active_page
    render_topbar(active_page, stats, len(st.session_state.doc_scope_ids))

    if active_page == "Dashboard":
        render_dashboard(stats, st.session_state.messages)
    elif active_page == "AI Chat":
        render_chat(document_details, st.session_state.top_k, max_upload_mb)
    elif active_page == "My Documents":
        render_documents(document_details, st.session_state.top_k, max_upload_mb)
    elif active_page == "Image Analysis":
        render_image_analysis(max_upload_mb)
    elif active_page == "Audio Analysis":
        render_audio_analysis(max_upload_mb)
    elif active_page == "Video Analysis":
        render_video_analysis(max_upload_mb)
    elif active_page == "Chat History":
        render_chat_history(st.session_state.messages)
    elif active_page == "Settings":
        render_settings(model_info, stats, max_upload_mb)

    render_footer()


if __name__ == "__main__":
    main()
