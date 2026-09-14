import streamlit as st
from src.rag_chain import ask_question

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="JavaMind AI",
    page_icon="☕",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------------
# Session State
# -----------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []


# -----------------------------
# Custom CSS
# -----------------------------
st.markdown("""
<style>

    /* Main background */
    .stApp {
        background: #f7f9fc;
    }

    /* Remove top padding */
    .block-container {
        padding-top: 2rem;
        max-width: 1100px;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: #111827;
        border-right: 1px solid #263244;
    }

    section[data-testid="stSidebar"] * {
        color: #e5e7eb;
    }

    /* Logo */
    .logo {
        font-size: 30px;
        font-weight: 800;
        margin-bottom: 5px;
    }

    .logo span {
        color: #60a5fa;
    }

    .sidebar-subtitle {
        color: #9ca3af !important;
        font-size: 14px;
        margin-bottom: 25px;
    }

    /* Sidebar card */
    .info-card {
        background: #1f2937;
        border: 1px solid #374151;
        border-radius: 14px;
        padding: 16px;
        margin-top: 15px;
    }

    .info-title {
        font-weight: 700;
        margin-bottom: 8px;
    }

    .info-text {
        color: #9ca3af !important;
        font-size: 13px;
        line-height: 1.6;
    }

    /* Header */
    .main-title {
        font-size: 38px;
        font-weight: 800;
        color: #111827;
        margin-bottom: 4px;
    }

    .main-subtitle {
        color: #6b7280;
        font-size: 16px;
        margin-bottom: 25px;
    }

    /* Welcome card */
    .welcome-card {
        background: white;
        border: 1px solid #e5e7eb;
        border-radius: 20px;
        padding: 28px;
        margin-bottom: 25px;
        box-shadow: 0 8px 30px rgba(0,0,0,0.04);
    }

    .welcome-title {
        font-size: 24px;
        font-weight: 700;
        color: #111827;
    }

    .welcome-text {
        color: #6b7280;
        line-height: 1.7;
    }

    /* Suggestion buttons */
    div.stButton > button {
        border-radius: 12px;
        border: 1px solid #dbe3ef;
        background: white;
        color: #374151;
        font-weight: 500;
        min-height: 48px;
        transition: 0.2s;
    }

    div.stButton > button:hover {
        border-color: #60a5fa;
        color: #2563eb;
        background: #eff6ff;
    }

    /* Chat messages */
    [data-testid="stChatMessage"] {
        border-radius: 16px;
        padding: 10px 15px;
        margin-bottom: 10px;
    }

    /* Chat input */
    [data-testid="stChatInput"] {
        border-radius: 18px;
    }

    /* Footer */
    .footer {
        text-align: center;
        color: #9ca3af;
        font-size: 12px;
        margin-top: 30px;
        padding: 15px;
    }

</style>
""", unsafe_allow_html=True)


# -----------------------------
# Sidebar
# -----------------------------
with st.sidebar:

    st.markdown(
        '<div class="logo">☕ <span>JavaMind</span> AI</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sidebar-subtitle">Your Core Java AI Assistant</div>',
        unsafe_allow_html=True
    )

    if st.button("🧹 Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.markdown(
        """
        <div class="info-card">
            <div class="info-title">📚 Knowledge Base</div>
            <div class="info-text">
                Core Java Interview Q&A<br><br>
                Ask questions related to the uploaded
                Core Java document.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <div class="info-card">
            <div class="info-title">⚡ Powered By</div>
            <div class="info-text">
                • Python<br>
                • LangChain<br>
                • ChromaDB<br>
                • HuggingFace Embeddings<br>
                • Groq LLM
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <div class="info-card">
            <div class="info-title">💡 Tip</div>
            <div class="info-text">
                Ask specific questions for better
                answers from the knowledge base.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


# -----------------------------
# Main Header
# -----------------------------
st.markdown(
    '<div class="main-title">☕ JavaMind AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="main-subtitle">'
    'Learn Core Java with your AI-powered document assistant'
    '</div>',
    unsafe_allow_html=True
)


# -----------------------------
# Welcome Section
# -----------------------------
if not st.session_state.messages:

    st.markdown(
        """
        <div class="welcome-card">
            <div class="welcome-title">
                👋 Welcome to JavaMind AI
            </div>
            <div class="welcome-text">
                I can answer questions from your Core Java
                Interview Q&A document. Ask me about
                inheritance, polymorphism, abstraction,
                encapsulation, OOP concepts and more.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("### 💡 Try asking")

    col1, col2 = st.columns(2)

    with col1:
        if st.button(
            "🔹 What is inheritance in Java?",
            use_container_width=True
        ):
            st.session_state.messages.append(
                {
                    "role": "user",
                    "content": "What is inheritance in Java?"
                }
            )
            st.rerun()

        if st.button(
            "🔹 What is polymorphism?",
            use_container_width=True
        ):
            st.session_state.messages.append(
                {
                    "role": "user",
                    "content": "What is polymorphism?"
                }
            )
            st.rerun()

    with col2:
        if st.button(
            "🔹 What is encapsulation?",
            use_container_width=True
        ):
            st.session_state.messages.append(
                {
                    "role": "user",
                    "content": "What is encapsulation?"
                }
            )
            st.rerun()

        if st.button(
            "🔹 What is abstraction?",
            use_container_width=True
        ):
            st.session_state.messages.append(
                {
                    "role": "user",
                    "content": "What is abstraction?"
                }
            )
            st.rerun()


# -----------------------------
# Display Chat History
# -----------------------------
for message in st.session_state.messages:

    with st.chat_message(
        message["role"],
        avatar="👤" if message["role"] == "user" else "🤖"
    ):
        st.markdown(message["content"])


# -----------------------------
# Process Suggested Questions
# -----------------------------
if st.session_state.messages:

    last_message = st.session_state.messages[-1]

    if last_message["role"] == "user":

        # Check if answer already exists
        if (
            len(st.session_state.messages) == 1
            or st.session_state.messages[-1]["role"] == "user"
        ):

            with st.chat_message("assistant", avatar="🤖"):

                with st.spinner("Thinking..."):
                    answer = ask_question(last_message["content"])

                st.markdown(answer)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer
                    }
                )


# -----------------------------
# Chat Input
# -----------------------------
question = st.chat_input(
    "Ask anything about Core Java..."
)

if question:

    st.session_state.messages.append(
        {
            "role": "user",
            "content": question
        }
    )

    st.rerun()


# -----------------------------
# Footer
# -----------------------------
st.markdown(
    """
    <div class="footer">
        JavaMind AI • RAG-based Core Java Assistant
    </div>
    """,
    unsafe_allow_html=True
)