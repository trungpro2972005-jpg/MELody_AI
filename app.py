from __future__ import annotations

from typing import Any
import re

import streamlit as st

from modules.chatbot import MelodyChatbot


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="MELody AI | Trợ lý nhạc lý",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# 2. NEON DARK THEME
# ============================================================

st.markdown(
    r"""
    <style>
    :root {
        color-scheme: dark;
        --mel-bg: #080611;
        --mel-bg-soft: #0d0a19;
        --mel-panel: #100c20;
        --mel-panel-2: #17112b;
        --mel-border: rgba(174, 115, 255, .22);
        --mel-border-strong: rgba(177, 92, 255, .48);
        --mel-text: #f4efff;
        --mel-muted: #a99fbd;
        --mel-purple: #b15cff;
        --mel-purple-2: #8b5cf6;
        --mel-cyan: #48e4ff;
        --mel-glow: rgba(177, 92, 255, .22);
    }

    html, body, [data-testid="stAppViewContainer"], .stApp {
        background: var(--mel-bg) !important;
        color: var(--mel-text) !important;
    }

    .stApp {
        background-image:
            radial-gradient(ellipse at 78% 4%, rgba(139, 92, 246, .15), transparent 34%),
            radial-gradient(ellipse at 10% 42%, rgba(72, 228, 255, .055), transparent 30%),
            linear-gradient(135deg, #080611 0%, #0b0817 52%, #090713 100%) !important;
    }

    [data-testid="stHeader"] {
        background: rgba(8, 6, 17, .88) !important;
        border-bottom: 1px solid rgba(177, 92, 255, .12);
    }

    [data-testid="stToolbar"] { right: 1rem; }
    [data-testid="stDecoration"] { display: none; }

    .block-container {
        max-width: 1160px;
        padding-top: 2rem !important;
        padding-bottom: 7rem !important;
    }

    .stApp p, .stApp li, .stApp label, .stApp small,
    .stApp [data-testid="stMarkdownContainer"],
    .stApp [data-testid="stCaptionContainer"] {
        color: var(--mel-text);
    }

    .stApp h1, .stApp h2, .stApp h3, .stApp h4 {
        color: #fbf8ff !important;
        letter-spacing: -.025em;
    }

    .stApp [data-testid="stCaptionContainer"] p,
    .muted-copy {
        color: var(--mel-muted) !important;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background:
            radial-gradient(ellipse at 40% 0%, rgba(139, 92, 246, .16), transparent 42%),
            linear-gradient(180deg, #0d0919 0%, #090713 100%) !important;
        border-right: 1px solid rgba(177, 92, 255, .2);
        min-width: 285px;
        max-width: 285px;
    }

    section[data-testid="stSidebar"] > div {
        background: transparent !important;
    }

    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] small {
        color: var(--mel-text) !important;
    }

    section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
        gap: .75rem;
    }

    .melody-brand {
        padding: .55rem .15rem 1.1rem;
    }

    .melody-brand-mark {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 48px;
        height: 48px;
        margin-bottom: .8rem;
        border: 1px solid rgba(72, 228, 255, .38);
        border-radius: 15px;
        color: var(--mel-cyan);
        background: linear-gradient(145deg, rgba(177, 92, 255, .2), rgba(72, 228, 255, .08));
        box-shadow: 0 0 24px rgba(72, 228, 255, .12), inset 0 0 18px rgba(177, 92, 255, .1);
        font-size: 1.55rem;
    }

    .melody-brand-name {
        color: #fff !important;
        font-size: 1.48rem;
        font-weight: 850;
        letter-spacing: -.045em;
    }

    .melody-brand-sub {
        margin-top: .2rem;
        color: var(--mel-muted) !important;
        font-size: .82rem;
    }

    .sidebar-section-title {
        margin: .1rem 0 .2rem;
        color: #d9c5ff !important;
        font-size: .75rem;
        font-weight: 800;
        letter-spacing: .12em;
        text-transform: uppercase;
    }

    .sidebar-info-card {
        padding: .85rem .9rem;
        border: 1px solid var(--mel-border);
        border-radius: 15px;
        background: linear-gradient(145deg, rgba(28, 19, 49, .92), rgba(15, 12, 29, .95));
        box-shadow: inset 0 1px 0 rgba(255,255,255,.025);
    }

    .sidebar-info-label {
        color: var(--mel-muted) !important;
        font-size: .73rem;
        letter-spacing: .06em;
        text-transform: uppercase;
    }

    .sidebar-info-value {
        margin-top: .28rem;
        color: #fff !important;
        font-size: 1.45rem;
        font-weight: 800;
        line-height: 1.2;
    }

    .sidebar-info-note {
        margin-top: .15rem;
        color: var(--mel-muted) !important;
        font-size: .72rem;
    }

    .sidebar-note {
        padding: .75rem .8rem;
        border-left: 2px solid var(--mel-cyan);
        border-radius: 0 10px 10px 0;
        background: rgba(72, 228, 255, .055);
        color: #bcb3cc !important;
        font-size: .78rem;
        line-height: 1.55;
    }

    section[data-testid="stSidebar"] hr {
        border-color: rgba(177, 92, 255, .18) !important;
        margin: .4rem 0 .65rem !important;
    }

    /* Hero */
    .melody-hero {
        position: relative;
        isolation: isolate;
        overflow: hidden;
        margin: .15rem 0 2rem;
        padding: 2.15rem 2.1rem 1.85rem;
        border: 1px solid rgba(177, 92, 255, .42);
        border-radius: 25px;
        background:
            radial-gradient(ellipse at 84% 18%, rgba(177, 92, 255, .25), transparent 32%),
            radial-gradient(ellipse at 8% 100%, rgba(72, 228, 255, .10), transparent 34%),
            linear-gradient(118deg, #130d26 0%, #18102d 54%, #100d20 100%);
        box-shadow: 0 0 0 1px rgba(177, 92, 255, .06),
                    0 16px 50px rgba(0, 0, 0, .32),
                    0 0 42px rgba(139, 92, 246, .12);
    }

    .melody-hero::before {
        content: "";
        position: absolute;
        z-index: -1;
        width: 320px;
        height: 320px;
        right: -90px;
        top: -170px;
        border: 1px solid rgba(72, 228, 255, .18);
        border-radius: 50%;
        box-shadow: 0 0 0 28px rgba(72, 228, 255, .025), 0 0 0 58px rgba(177, 92, 255, .025);
    }

    .hero-eyebrow {
        margin-bottom: .65rem;
        color: var(--mel-cyan) !important;
        font-size: .72rem;
        font-weight: 850;
        letter-spacing: .2em;
        text-transform: uppercase;
    }

    .hero-title {
        margin: 0;
        color: #fff !important;
        font-size: clamp(2.3rem, 5vw, 3.5rem);
        font-weight: 900;
        letter-spacing: -.065em;
        line-height: 1.05;
        text-shadow: 0 0 28px rgba(177, 92, 255, .25);
    }

    .hero-title span { color: var(--mel-purple) !important; }

    .hero-description {
        max-width: 690px;
        margin: .85rem 0 0;
        color: #c5bdd5 !important;
        font-size: .98rem;
        line-height: 1.75;
    }

    .hero-pills {
        display: flex;
        flex-wrap: wrap;
        gap: .55rem;
        margin-top: 1.25rem;
    }

    .hero-pill {
        padding: .38rem .72rem;
        border: 1px solid rgba(177, 92, 255, .30);
        border-radius: 999px;
        color: #e8dcff !important;
        background: rgba(177, 92, 255, .09);
        font-size: .73rem;
        font-weight: 650;
    }

    .hero-pill.cyan {
        border-color: rgba(72, 228, 255, .3);
        color: #b9f6ff !important;
        background: rgba(72, 228, 255, .06);
    }

    .section-kicker {
        margin: 0 0 .28rem;
        color: var(--mel-cyan) !important;
        font-size: .7rem;
        font-weight: 850;
        letter-spacing: .18em;
        text-transform: uppercase;
    }

    .section-heading {
        margin: 0 0 .35rem;
        color: #fff !important;
        font-size: 1.42rem;
        font-weight: 800;
        letter-spacing: -.035em;
    }

    .section-description {
        margin: 0 0 1.05rem;
        color: var(--mel-muted) !important;
        font-size: .89rem;
    }

    /* Buttons */
    div[data-testid="stButton"] > button {
        min-height: 3.45rem;
        width: 100%;
        padding: .65rem .9rem;
        border: 1px solid rgba(177, 92, 255, .28) !important;
        border-radius: 14px !important;
        color: #eee6ff !important;
        background: linear-gradient(130deg, rgba(24, 17, 42, .98), rgba(16, 13, 31, .98)) !important;
        font-weight: 650 !important;
        white-space: normal !important;
        box-shadow: 0 5px 18px rgba(0,0,0,.14), inset 0 1px 0 rgba(255,255,255,.025);
        transition: border-color .18s ease, box-shadow .18s ease, transform .18s ease;
    }

    div[data-testid="stButton"] > button:hover {
        border-color: rgba(72, 228, 255, .65) !important;
        color: #fff !important;
        background: linear-gradient(130deg, rgba(42, 25, 67, .98), rgba(17, 22, 42, .98)) !important;
        box-shadow: 0 0 0 1px rgba(72, 228, 255, .08), 0 0 24px rgba(139, 92, 246, .18);
        transform: translateY(-2px);
    }

    div[data-testid="stButton"] > button:focus {
        box-shadow: 0 0 0 .15rem rgba(177, 92, 255, .2) !important;
    }

    /* Chat messages */
    [data-testid="stChatMessage"] {
        margin: .7rem 0;
        padding: 1rem 1.1rem;
        border: 1px solid rgba(177, 92, 255, .19);
        border-radius: 18px;
        background: linear-gradient(145deg, rgba(20, 15, 36, .96), rgba(13, 11, 26, .96));
        box-shadow: 0 8px 24px rgba(0,0,0,.14);
    }

    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p {
        color: #eee9f8 !important;
        line-height: 1.72;
    }

    [data-testid="stChatMessage"] [data-testid="stCaptionContainer"] p {
        color: #a99fbd !important;
    }

    [data-testid="stChatMessage"] [data-testid="chatAvatarIcon-assistant"] {
        color: var(--mel-cyan) !important;
    }

    /* Chat input */
    [data-testid="stBottom"] {
        background: linear-gradient(180deg, rgba(8, 6, 17, 0), rgba(8, 6, 17, .96) 22%) !important;
    }

    [data-testid="stBottomBlockContainer"] {
        max-width: 1160px;
        padding-top: .75rem !important;
        padding-bottom: 1rem !important;
    }

    [data-testid="stChatInput"] {
        border: 1px solid rgba(177, 92, 255, .38) !important;
        border-radius: 17px !important;
        background: #151027 !important;
        box-shadow: 0 0 0 1px rgba(177, 92, 255, .06), 0 0 30px rgba(139, 92, 246, .13) !important;
    }

    [data-testid="stChatInput"]:focus-within {
        border-color: rgba(72, 228, 255, .72) !important;
        box-shadow: 0 0 0 1px rgba(72, 228, 255, .16), 0 0 30px rgba(72, 228, 255, .10) !important;
    }

    [data-testid="stChatInput"] textarea {
        color: #fff !important;
        caret-color: var(--mel-cyan);
    }

    [data-testid="stChatInput"] textarea::placeholder {
        color: #8f86a3 !important;
        opacity: 1;
    }

    [data-testid="stChatInput"] button {
        color: var(--mel-cyan) !important;
        background: rgba(177, 92, 255, .13) !important;
        border-radius: 10px !important;
    }

    /* Native widgets */
    [data-testid="stExpander"] {
        border: 1px solid var(--mel-border) !important;
        border-radius: 14px !important;
        background: rgba(17, 13, 31, .9) !important;
    }

    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] summary p {
        color: #e9ddff !important;
    }

    [data-testid="stAlert"] {
        border-radius: 13px !important;
        background: rgba(24, 17, 42, .95) !important;
        color: var(--mel-text) !important;
    }

    [data-testid="stToggle"] label,
    [data-testid="stCheckbox"] label {
        color: var(--mel-text) !important;
    }

    [data-testid="stSpinner"] p { color: #d7c9ef !important; }

    .melody-footer {
        margin-top: 2.1rem;
        padding-top: 1rem;
        border-top: 1px solid rgba(177, 92, 255, .15);
        color: #817792 !important;
        font-size: .75rem;
        text-align: center;
    }

    @media (max-width: 760px) {
        .block-container {
            padding: 1rem 1rem 7rem !important;
        }
        section[data-testid="stSidebar"] {
            min-width: unset;
            max-width: unset;
        }
        .melody-hero {
            padding: 1.55rem 1.25rem;
            border-radius: 19px;
        }
        .hero-title { font-size: 2.45rem; }
        .hero-description { font-size: .9rem; }
        [data-testid="stBottomBlockContainer"] {
            padding-left: 1rem !important;
            padding-right: 1rem !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 3. CHATBOT RESOURCE AND SESSION STATE
# ============================================================

@st.cache_resource(show_spinner=False)
def load_chatbot() -> MelodyChatbot:
    """Khởi tạo một chatbot dùng chung trong phiên chạy Streamlit."""
    return MelodyChatbot()


if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_question" not in st.session_state:
    st.session_state.pending_question = None

if "include_citations" not in st.session_state:
    st.session_state.include_citations = False


# ============================================================
# 4. DISPLAY HELPERS
# ============================================================

def parse_question_answer_pairs(excerpt: str) -> list[dict[str, str]]:
    """Tách question, answer và reasoning từ nội dung JSON dạng văn bản."""
    fields = list(
        re.finditer(
            r"\b(question|answer|reasoning)\s*:",
            excerpt,
            flags=re.IGNORECASE,
        )
    )

    pairs: list[dict[str, str]] = []
    current: dict[str, str] = {}

    for index, field in enumerate(fields):
        label = field.group(1).lower()
        value_start = field.end()
        value_end = (
            fields[index + 1].start()
            if index + 1 < len(fields)
            else len(excerpt)
        )
        value = excerpt[value_start:value_end].strip().strip(" ;")

        if label == "question":
            if current.get("question") and current.get("answer"):
                pairs.append(current)
            current = {"question": value}
        elif label == "answer" and current.get("question"):
            current["answer"] = value
        elif label == "reasoning" and current.get("question"):
            current["reasoning"] = value

    if current.get("question") and current.get("answer"):
        pairs.append(current)

    return pairs


def render_citations(message: dict[str, Any]) -> None:
    """Hiển thị nguồn JSON theo từng cặp câu hỏi – đáp án dễ theo dõi."""
    if not message.get("citations_enabled", False):
        return

    citations = message.get("citations", []) or []

    with st.expander("📚 Xem nguồn kiến thức JSON", expanded=False):
        if not citations:
            st.caption("Chưa có đoạn JSON phù hợp để hiển thị.")
            return

        for index, citation in enumerate(citations, start=1):
            name = citation.get("name") or "Kiến thức nhạc lý"
            category = citation.get("category_name") or "Nhạc lý cơ bản"
            section = (
                citation.get("section_name")
                or citation.get("section")
                or "Nội dung"
            )
            source_file = citation.get("source_file") or "Không xác định"
            excerpt = str(
                citation.get("text") or "Không có nội dung trích dẫn."
            )

            with st.expander(f"{index}. {name}", expanded=False):
                st.caption(f"{category} · {section} · `{source_file}`")
                question_answer_pairs = parse_question_answer_pairs(excerpt)

                if question_answer_pairs:
                    for pair_index, pair in enumerate(
                        question_answer_pairs,
                        start=1,
                    ):
                        st.markdown(f"**Câu hỏi {pair_index}:**")
                        st.markdown(pair["question"])
                        st.markdown("**Đáp án:**")
                        st.markdown(pair["answer"])

                        if pair.get("reasoning"):
                            st.markdown("**Giải thích:**")
                            st.markdown(pair["reasoning"])

                        if pair_index < len(question_answer_pairs):
                            st.divider()
                else:
                    # Giữ cách hiển thị cũ nếu đoạn trích không có cặp hỏi đáp.
                    st.markdown(excerpt)


def render_assistant_content(message: dict[str, Any]) -> None:
    """Hiển thị câu trả lời trước, thông tin nguồn ở một dòng gọn."""
    if message.get("is_error"):
        st.error(message.get("answer", "Đã xảy ra lỗi."))
        detail = message.get("error_detail")
        if detail:
            with st.expander("Chi tiết kỹ thuật"):
                st.code(detail)
        return

    answer = message.get("answer") or "Mình chưa tạo được câu trả lời."

    # Các câu trả lời cấu trúc từ JSON thường được ngăn bằng dấu chấm phẩy.
    # Chuyển các mục thành danh sách để người học dễ đọc hơn.
    if answer.count(";") >= 3 and (
        "Bậc I đến II:" in answer or "Khoảng cách giữa các bậc:" in answer
    ):
        parts = [part.strip().rstrip(".") for part in answer.split(";") if part.strip()]
        for part in parts:
            st.markdown(f"- {part}")
    else:
        st.markdown(answer)

    knowledge_name = message.get("knowledge_name")
    source_file = message.get("source_file")
    if knowledge_name or source_file:
        source_text = " · ".join(
            value for value in [knowledge_name, f"`{source_file}`" if source_file else None]
            if value
        )
        st.caption(f"Nguồn kiến thức: {source_text}")

    render_citations(message)


def render_assistant_message(message: dict[str, Any]) -> None:
    with st.chat_message("assistant", avatar="🎵"):
        render_assistant_content(message)


def process_user_question(question_text: str) -> None:
    """Gửi câu hỏi tới chatbot, lưu và hiển thị câu trả lời."""
    st.session_state.messages.append(
        {"role": "user", "content": question_text}
    )

    with st.chat_message("user", avatar="👤"):
        st.markdown(question_text)

    with st.chat_message("assistant", avatar="🎵"):
        try:
            with st.spinner("MELody AI đang tìm kiếm trong kho kiến thức..."):
                chatbot = load_chatbot()
                response = chatbot.process_question(
                    query=question_text,
                    include_citations=st.session_state.include_citations,
                )

            assistant_message = {
                "role": "assistant",
                "answer": response.get(
                    "answer", "Mình chưa tạo được câu trả lời."
                ),
                "knowledge_name": response.get("knowledge_name"),
                "source_file": response.get("source_file"),
                "citations": response.get("citations", []) or [],
                "citations_enabled": bool(
                    response.get("retrieval_info", {}).get(
                        "citations_enabled",
                        st.session_state.include_citations,
                    )
                ),
                "retrieval_info": response.get("retrieval_info", {}),
            }

            render_assistant_content(assistant_message)
            st.session_state.messages.append(assistant_message)

        except Exception as error:
            assistant_message = {
                "role": "assistant",
                "answer": (
                    "Đã xảy ra lỗi khi xử lý câu hỏi. "
                    "Bạn có thể kiểm tra chi tiết kỹ thuật bên dưới."
                ),
                "is_error": True,
                "error_detail": f"{type(error).__name__}: {error}",
                "citations": [],
                "citations_enabled": False,
            }
            render_assistant_content(assistant_message)
            st.session_state.messages.append(assistant_message)


# ============================================================
# 5. SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown(
        """
        <div class="melody-brand">
          <div class="melody-brand-mark">♫</div>
          <div class="melody-brand-name">MELody AI</div>
          <div class="melody-brand-sub">Trợ lý giải đáp nhạc lý cơ bản</div>
        </div>
        <div class="sidebar-section-title">Kho học liệu</div>
        """,
        unsafe_allow_html=True,
    )

    json_col, units_col = st.columns(2)

    with json_col:
        st.markdown(
            """
            <div class="sidebar-info-card">
              <div class="sidebar-info-label">Nguồn chính</div>
              <div class="sidebar-info-value">11</div>
              <div class="sidebar-info-note">tệp JSON</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with units_col:
        st.markdown(
            """
            <div class="sidebar-info-card">
              <div class="sidebar-info-label">Kiến thức</div>
              <div class="sidebar-info-value">131</div>
              <div class="sidebar-info-note">đơn vị kiến thức</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="sidebar-note">11 tệp JSON là nguồn kiến thức chính. Các đoạn JSON liên quan được hiển thị khi bật trích dẫn.</div>',
        unsafe_allow_html=True,
    )

    st.divider()
    st.markdown(
        '<div class="sidebar-section-title">Tùy chọn</div>',
        unsafe_allow_html=True,
    )

    st.toggle(
        "Hiển thị trích dẫn JSON",
        key="include_citations",
        help=(
            "Bật để hiển thị các đoạn kiến thức JSON liên quan "
            "đến câu trả lời."
        ),
    )

    st.caption(
        "Khi tắt, chatbot vẫn sử dụng kho JSON để trả lời "
        "nhưng không hiển thị phần trích dẫn."
    )

    st.divider()

    if st.button("Xóa cuộc trò chuyện", use_container_width=True):
        st.session_state.messages = []
        st.session_state.pending_question = None
        st.rerun()

    st.markdown(
        '<div class="melody-footer">MELody AI · Phiên bản đồ án</div>',
        unsafe_allow_html=True,
    )


# ============================================================
# 6. MAIN HERO AND CHAT INTRO
# ============================================================

st.markdown(
    """
    <section class="melody-hero">
      <div class="hero-eyebrow">Music theory · Local knowledge assistant</div>
      <h1 class="hero-title">MELody <span>AI</span></h1>
      <p class="hero-description">
        Trợ lý giải đáp nhạc lý cơ bản bằng tiếng Việt. Đặt câu hỏi để tra cứu
        kiến thức từ 11 tệp JSON và xem các đoạn kiến thức được sử dụng làm nguồn tham khảo.
      </p>
      <div class="hero-pills">
        <span class="hero-pill">11 tệp kiến thức JSON</span>
        <span class="hero-pill">Trích dẫn nội dung JSON</span>
        <span class="hero-pill cyan">Hybrid Search + Reranking</span>
      </div>
    </section>
    <div class="section-kicker">Không gian trao đổi</div>
    <div class="section-heading">Trò chuyện cùng MELody AI</div>
    <div class="section-description">Hỏi một khái niệm, quy tắc hoặc nội dung nhạc lý cơ bản.</div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 7. CHAT HISTORY AND SUGGESTED QUESTIONS
# ============================================================

for saved_message in st.session_state.messages:
    if saved_message.get("role") == "user":
        with st.chat_message("user", avatar="👤"):
            st.markdown(saved_message.get("content", ""))

    elif saved_message.get("role") == "assistant":
        render_assistant_message(saved_message)


if not st.session_state.messages:
    st.markdown(
        '<div class="section-description">Một vài câu hỏi gợi ý để bạn bắt đầu:</div>',
        unsafe_allow_html=True,
    )

    suggested_questions = [
        "Hợp âm Đô trưởng gồm những nốt nào?",
        "Gam thứ tự nhiên có cấu tạo như thế nào?",
        "Khóa Sol nằm ở dòng nào?",
        "Số phía trên của số chỉ nhịp có ý nghĩa gì?",
    ]

    suggestion_columns = st.columns(2)

    for index, suggested_question in enumerate(suggested_questions):
        with suggestion_columns[index % 2]:
            if st.button(
                f"✦  {suggested_question}",
                key=f"suggestion_{index}",
                use_container_width=True,
            ):
                st.session_state.pending_question = suggested_question
                st.rerun()


# ============================================================
# 8. CHAT INPUT
# ============================================================

question_from_input = st.chat_input("Nhập câu hỏi nhạc lý của bạn...")
pending_question = st.session_state.pending_question
st.session_state.pending_question = None

active_question = question_from_input or pending_question

if active_question:
    process_user_question(active_question)


# ============================================================
# 9. FOOTER
# ============================================================

st.markdown(
    '<div class="melody-footer">MELody AI · Trợ lý giải đáp nhạc lý cơ bản</div>',
    unsafe_allow_html=True,
)