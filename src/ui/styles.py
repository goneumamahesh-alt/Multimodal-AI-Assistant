"""Modern SaaS design tokens and CSS styles for Intelligent Document Assistant."""

import streamlit as st


SAAS_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    :root {
        --ida-bg: #f8fafc;
        --ida-surface: #ffffff;
        --ida-surface-muted: #f1f5f9;
        --ida-border: #e2e8f0;
        --ida-border-strong: #cbd5e1;
        --ida-navy: #0f172a;
        --ida-text: #1e293b;
        --ida-muted: #64748b;
        --ida-blue: #2563eb;
        --ida-blue-soft: #eff6ff;
        --ida-violet: #7c3aed;
        --ida-violet-soft: #f5f3ff;
        --ida-green: #059669;
        --ida-green-soft: #ecfdf5;
        --ida-amber: #d97706;
        --ida-amber-soft: #fffbeb;
    }

    html, body, [class*="css"], .stApp {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        color: var(--ida-navy);
    }

    .stApp {
        background-color: var(--ida-bg);
    }

    /* Hide default Streamlit deploy noise while keeping mobile sidebar toggle accessible */
    [data-testid="stToolbar"] {
        right: 1rem;
    }

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1180px;
    }

    /* Light SaaS Sidebar Navigation Rail */
    section[data-testid="stSidebar"] {
        background-color: var(--ida-surface);
        border-right: 1px solid var(--ida-border);
    }

    section[data-testid="stSidebar"] .block-container,
    section[data-testid="stSidebar"] > div {
        padding-top: 1.25rem;
    }

    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] div {
        color: var(--ida-text);
    }

    /* Brand mark in sidebar */
    .ida-brand {
        display: flex;
        align-items: center;
        gap: 0.75rem;
        padding: 0.25rem 0.25rem 0.75rem 0.25rem;
        margin-bottom: 0.5rem;
        border-bottom: 1px solid var(--ida-border);
    }

    .ida-brand-icon {
        width: 40px;
        height: 40px;
        border-radius: 12px;
        background: linear-gradient(135deg, #2563eb 0%, #7c3aed 100%);
        color: #ffffff !important;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.15rem;
        font-weight: 700;
        flex-shrink: 0;
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.22);
    }

    .ida-brand-title {
        font-size: 0.96rem;
        font-weight: 700;
        color: var(--ida-navy) !important;
        line-height: 1.25;
        margin: 0;
    }

    .ida-brand-sub {
        font-size: 0.74rem;
        color: var(--ida-muted) !important;
        line-height: 1.3;
        margin-top: 2px;
    }

    .ida-nav-label {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: var(--ida-muted) !important;
        margin: 0.75rem 0 0.45rem 0.25rem;
    }

    /* Sidebar navigation buttons */
    section[data-testid="stSidebar"] div.stButton > button {
        width: 100%;
        justify-content: flex-start;
        text-align: left;
        border-radius: 10px;
        padding: 0.55rem 0.85rem;
        min-height: 42px;
        font-size: 0.9rem;
        font-weight: 500;
        border: 1px solid #e2e8f0;
        transition: all 0.15s ease;
        box-shadow: none;
    }

    section[data-testid="stSidebar"] div.stButton > button[kind="secondary"],
    section[data-testid="stSidebar"] div.stButton > button[data-testid="stBaseButton-secondary"] {
        background-color: #ffffff !important;
        border-color: #e2e8f0 !important;
        color: #1e293b !important;
    }

    section[data-testid="stSidebar"] div.stButton > button[kind="secondary"] p,
    section[data-testid="stSidebar"] div.stButton > button[kind="secondary"] span,
    section[data-testid="stSidebar"] div.stButton > button[data-testid="stBaseButton-secondary"] p,
    section[data-testid="stSidebar"] div.stButton > button[data-testid="stBaseButton-secondary"] span {
        color: #1e293b !important;
    }

    section[data-testid="stSidebar"] div.stButton > button[kind="secondary"]:hover,
    section[data-testid="stSidebar"] div.stButton > button[data-testid="stBaseButton-secondary"]:hover {
        background-color: #f1f5f9 !important;
        border-color: #cbd5e1 !important;
        color: #0f172a !important;
    }

    section[data-testid="stSidebar"] div.stButton > button[kind="primary"],
    section[data-testid="stSidebar"] div.stButton > button[data-testid="stBaseButton-primary"] {
        background: linear-gradient(135deg, #eff6ff 0%, #f5f3ff 100%) !important;
        border: 1px solid #93c5fd !important;
        color: #1d4ed8 !important;
        font-weight: 600 !important;
    }

    section[data-testid="stSidebar"] div.stButton > button[kind="primary"] p,
    section[data-testid="stSidebar"] div.stButton > button[kind="primary"] span,
    section[data-testid="stSidebar"] div.stButton > button[data-testid="stBaseButton-primary"] p,
    section[data-testid="stSidebar"] div.stButton > button[data-testid="stBaseButton-primary"] span {
        color: #1d4ed8 !important;
        font-weight: 600 !important;
    }

    .ida-sidebar-status {
        background: var(--ida-bg);
        border: 1px solid var(--ida-border);
        border-radius: 12px;
        padding: 0.85rem;
        margin-top: 1rem;
    }

    .ida-sidebar-status-title {
        font-size: 0.76rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: var(--ida-muted) !important;
        margin-bottom: 0.4rem;
    }

    .ida-sidebar-status-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 0.83rem;
        padding: 0.2rem 0;
        color: var(--ida-text) !important;
    }

    /* Top SaaS Workspace Bar */
    .ida-topbar {
        background: var(--ida-surface);
        border: 1px solid var(--ida-border);
        border-radius: 16px;
        padding: 1rem 1.35rem;
        margin-bottom: 1.25rem;
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 0.75rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }

    .ida-topbar-left h2 {
        margin: 0;
        font-size: 1.25rem;
        font-weight: 700;
        color: var(--ida-navy);
        line-height: 1.25;
    }

    .ida-topbar-left p {
        margin: 0.2rem 0 0 0;
        font-size: 0.84rem;
        color: var(--ida-muted);
    }

    .ida-topbar-pills {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        align-items: center;
    }

    .ida-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        padding: 0.32rem 0.7rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        border: 1px solid var(--ida-border);
        background: var(--ida-bg);
        color: var(--ida-text);
    }

    .ida-pill-blue {
        background: var(--ida-blue-soft);
        border-color: #bfdbfe;
        color: var(--ida-blue);
    }

    .ida-pill-violet {
        background: var(--ida-violet-soft);
        border-color: #ddd6fe;
        color: var(--ida-violet);
    }

    .ida-pill-green {
        background: var(--ida-green-soft);
        border-color: #a7f3d0;
        color: var(--ida-green);
    }

    .ida-pill-amber {
        background: var(--ida-amber-soft);
        border-color: #fde68a;
        color: var(--ida-amber);
    }

    /* Overview Hero Banner */
    .ida-hero {
        background: linear-gradient(135deg, #ffffff 0%, #eff6ff 55%, #f5f3ff 100%);
        border: 1px solid #dbeafe;
        border-radius: 18px;
        padding: 1.75rem 2rem;
        margin-bottom: 1.25rem;
        box-shadow: 0 4px 20px rgba(37, 99, 235, 0.06);
    }

    .ida-hero-badge {
        display: inline-block;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        background: rgba(37, 99, 235, 0.1);
        color: var(--ida-blue);
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.02em;
        margin-bottom: 0.65rem;
    }

    .ida-hero h1 {
        margin: 0;
        font-size: 1.85rem;
        font-weight: 800;
        color: var(--ida-navy);
        letter-spacing: -0.02em;
        line-height: 1.2;
    }

    .ida-hero-subtitle {
        margin: 0.45rem 0 0.5rem 0;
        font-size: 1rem;
        color: var(--ida-text);
        font-weight: 500;
    }

    .ida-hero-tagline {
        margin: 0;
        font-size: 0.88rem;
        color: var(--ida-muted);
    }

    /* Stat Cards */
    .ida-stat-card {
        background: var(--ida-surface);
        border: 1px solid var(--ida-border);
        border-radius: 14px;
        padding: 1.1rem 1.2rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        transition: transform 0.15s ease, box-shadow 0.15s ease;
        height: 100%;
    }

    .ida-stat-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.06);
    }

    .ida-stat-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 0.55rem;
    }

    .ida-stat-label {
        font-size: 0.82rem;
        font-weight: 600;
        color: var(--ida-muted);
    }

    .ida-stat-icon {
        width: 32px;
        height: 32px;
        border-radius: 9px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 0.95rem;
    }

    .ida-stat-value {
        font-size: 1.75rem;
        font-weight: 800;
        color: var(--ida-navy);
        line-height: 1.15;
    }

    .ida-stat-caption {
        margin-top: 0.35rem;
        font-size: 0.78rem;
        color: var(--ida-muted);
    }

    /* Generic Section Card */
    .ida-card {
        background: var(--ida-surface);
        border: 1px solid var(--ida-border);
        border-radius: 16px;
        padding: 1.25rem 1.35rem;
        margin-bottom: 1rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }

    .ida-card-title {
        font-size: 1rem;
        font-weight: 700;
        color: var(--ida-navy);
        margin: 0 0 0.25rem 0;
    }

    .ida-card-subtitle {
        font-size: 0.84rem;
        color: var(--ida-muted);
        margin: 0 0 0.9rem 0;
    }

    /* Document Cards */
    .ida-doc-card {
        background: var(--ida-surface);
        border: 1px solid var(--ida-border);
        border-radius: 14px;
        padding: 1.05rem 1.15rem;
        margin-bottom: 0.75rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        transition: border-color 0.15s ease, box-shadow 0.15s ease;
    }

    .ida-doc-card:hover {
        border-color: #93c5fd;
        box-shadow: 0 6px 18px rgba(37, 99, 235, 0.06);
    }

    .ida-doc-card-selected {
        border-color: #93c5fd;
        background: linear-gradient(180deg, #ffffff 0%, #f8fbff 100%);
    }

    .ida-doc-top {
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        gap: 0.75rem;
        margin-bottom: 0.6rem;
    }

    .ida-doc-name {
        font-size: 0.96rem;
        font-weight: 700;
        color: var(--ida-navy);
        word-break: break-word;
    }

    .ida-doc-meta {
        font-size: 0.8rem;
        color: var(--ida-muted);
        margin-top: 0.25rem;
    }

    .ida-doc-badges {
        display: flex;
        flex-wrap: wrap;
        gap: 0.4rem;
        margin-top: 0.6rem;
    }

    /* Search Result Cards */
    .ida-result-card {
        background: var(--ida-surface);
        border: 1px solid var(--ida-border);
        border-left: 4px solid var(--ida-blue);
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.85rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }

    .ida-result-header {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 0.5rem;
        margin-bottom: 0.6rem;
    }

    .ida-result-title {
        font-weight: 700;
        font-size: 0.92rem;
        color: var(--ida-navy);
    }

    .ida-snippet {
        background: var(--ida-bg);
        border: 1px solid var(--ida-border);
        border-radius: 10px;
        padding: 0.85rem 1rem;
        font-size: 0.88rem;
        line-height: 1.6;
        color: var(--ida-text);
        white-space: pre-wrap;
        word-break: break-word;
    }

    /* Main-area Action Buttons */
    section[data-testid="stMain"] div.stButton > button {
        border-radius: 10px;
        font-weight: 600;
        min-height: 42px;
        transition: all 0.15s ease;
    }

    section[data-testid="stMain"] div.stButton > button[kind="secondary"],
    section[data-testid="stMain"] div.stButton > button[data-testid="stBaseButton-secondary"] {
        background: #ffffff !important;
        border: 1px solid #e2e8f0 !important;
        color: #0f172a !important;
    }

    section[data-testid="stMain"] div.stButton > button[kind="secondary"] p,
    section[data-testid="stMain"] div.stButton > button[data-testid="stBaseButton-secondary"] p {
        color: #0f172a !important;
    }

    section[data-testid="stMain"] div.stButton > button[kind="secondary"]:hover,
    section[data-testid="stMain"] div.stButton > button[data-testid="stBaseButton-secondary"]:hover {
        border-color: #2563eb !important;
        color: #2563eb !important;
        background: #eff6ff !important;
    }

    section[data-testid="stMain"] div.stButton > button[kind="primary"],
    section[data-testid="stMain"] div.stButton > button[data-testid="stBaseButton-primary"] {
        background: linear-gradient(135deg, #2563eb 0%, #7c3aed 100%) !important;
        border: none !important;
        color: #ffffff !important;
    }

    section[data-testid="stMain"] div.stButton > button[kind="primary"] p,
    section[data-testid="stMain"] div.stButton > button[data-testid="stBaseButton-primary"] p {
        color: #ffffff !important;
    }

    /* Chat Message Styling */
    [data-testid="stChatMessage"] {
        background: var(--ida-surface);
        border: 1px solid var(--ida-border);
        border-radius: 16px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.85rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }

    [data-testid="stChatMessage"] p,
    [data-testid="stChatMessage"] li,
    [data-testid="stChatMessage"] summary,
    [data-testid="stChatMessage"] summary * {
        color: var(--ida-navy);
    }

    .ida-citation-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.4rem;
        margin: 0.6rem 0 0.4rem 0;
    }

    /* Upload Dropzone */
    section[data-testid="stMain"] [data-testid="stFileUploaderDropzone"] {
        background: var(--ida-surface);
        border: 2px dashed #bfdbfe;
        border-radius: 16px;
        padding: 1.5rem;
    }

    /* Empty State */
    .ida-empty {
        background: var(--ida-surface);
        border: 1px dashed var(--ida-border-strong);
        border-radius: 16px;
        padding: 2rem 1.5rem;
        text-align: center;
        margin: 0.75rem 0;
    }

    .ida-empty-icon {
        font-size: 2rem;
        margin-bottom: 0.5rem;
    }

    .ida-empty-title {
        font-size: 1.02rem;
        font-weight: 700;
        color: var(--ida-navy);
        margin-bottom: 0.3rem;
    }

    .ida-empty-desc {
        font-size: 0.88rem;
        color: var(--ida-muted);
        max-width: 520px;
        margin: 0 auto;
    }

    /* Footer */
    .ida-footer {
        text-align: center;
        color: var(--ida-muted);
        font-size: 0.78rem;
        margin-top: 2.5rem;
        padding-top: 1.15rem;
        border-top: 1px solid var(--ida-border);
    }

    @media (max-width: 768px) {
        .block-container {
            padding-top: 1rem;
            padding-left: 1rem;
            padding-right: 1rem;
        }
        .ida-hero {
            padding: 1.25rem;
        }
        .ida-hero h1 {
            font-size: 1.45rem;
        }
        .ida-topbar {
            padding: 0.85rem 1rem;
        }
    }
</style>
"""


def inject_styles():
    """Inject the SaaS stylesheet into the Streamlit app."""
    st.markdown(SAAS_CSS, unsafe_allow_html=True)
