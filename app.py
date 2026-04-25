# SmartDoc AI - Intelligent Document Q&A System
# Bài tập lớn môn OSSD - Học kỳ Spring 2026
# Sinh viên thực hiện: Phạm QUốc Toàn
# Công nghệ: Streamlit, LangChain, FAISS, Ollama

import streamlit as st
import pandas as pd
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaLLM

from utils.nlp_helpers import get_embedder, get_cross_encoder, bo_qua_phan_think_cua_qwen, kiem_tra_tieng_viet, la_cau_hoi_tiep_theo, build_prompt
from utils.doc_helpers import xu_ly_file_upload, clear_document_state, load_raw_documents, build_indexes, get_active_retriever, collect_relevant_documents, build_chat_history_text, DEFAULT_TOP_K

def render_citations(relevant_docs):
    # Hàm in nguồn trích dẫn
    with st.expander("📄 Nguồn tham khảo — Citation"):
        st.markdown(f"*Tìm thấy {len(relevant_docs)} đoạn liên quan:*")

        for index, doc in enumerate(relevant_docs, start=1):
            page_number = doc.metadata.get("page", -1)
            page_display = page_number + 1 if page_number >= 0 else "N/A"
            file_name = doc.metadata.get("file_name", "Không rõ")
            file_type = doc.metadata.get("file_type", "")

            st.markdown(f"📌 **Nguồn {index}** — 📄 Trang **{page_display}** — File: `{file_name}` ({file_type})")
            st.markdown(
                f'<div class="citation-box">{doc.page_content}</div>',
                unsafe_allow_html=True,
            )
            st.markdown("---")


# 1. Cấu hình giao diện Streamlit ban đầu
st.set_page_config(
    page_title="SmartDoc AI",
    page_icon="🤖",
    layout="wide",
)

st.markdown(
    """
<style>
    .stApp { background-color: #F8F9FA !important; }
    .main p, .main span, .main label, .main div { color: #212529 !important; }
    .main h1, .main h2, .main h3, .main h4 { color: #212529 !important; }

    [data-testid="stSidebar"] { background-color: #2C2F33 !important; }
    [data-testid="stSidebar"] * { color: #FFFFFF !important; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] li,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] strong,
    [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p { color: #FFFFFF !important; }
    [data-testid="stSidebar"] [data-testid="stAlert"] p { color: #856404 !important; }
    [data-testid="stSidebar"] [data-baseweb="select"] span,
    [data-testid="stSidebar"] [data-baseweb="select"] div { color: #212529 !important; }
    [data-testid="stSidebar"] button {
        background-color: #40444B !important;
        color: #FFFFFF !important;
        border: 1px solid #72767D !important;
    }
    [data-testid="stSidebar"] button:hover {
        background-color: #5865F2 !important;
        border-color: #5865F2 !important;
    }

    .stTextInput input {
        background-color: #FFFFFF !important;
        color: #212529 !important;
        border: 1px solid #CED4DA !important;
    }
    .stTextInput input::placeholder { color: #6C757D !important; }

    .answer-box {
        background-color: #FFFFFF;
        border-left: 4px solid #007BFF;
        padding: 20px;
        border-radius: 8px;
        margin: 10px 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        color: #212529 !important;
    }
    .citation-box {
        background-color: #E8F4FD;
        border: 1px solid #B8DAFF;
        border-radius: 6px;
        padding: 12px;
        margin: 8px 0;
        font-size: 0.9em;
        color: #212529 !important;
    }
    .confidence-box {
        background-color: #FFF3CD;
        border: 1px solid #FFECB5;
        border-radius: 6px;
        padding: 12px;
        margin: 8px 0;
        color: #856404 !important;
    }
    .rewrite-box {
        background-color: #D1ECF1;
        border: 1px solid #BEE5EB;
        border-radius: 6px;
        padding: 10px;
        margin: 8px 0;
        color: #0C5460 !important;
    }
    .status-box {
        background-color: #FFFFFF;
        border: 1px solid #DEE2E6;
        border-radius: 8px;
        padding: 12px 16px;
        margin: 14px 0;
        color: #212529 !important;
    }
    .stSuccess p, [data-testid="stAlert"] p { color: #155724 !important; }
    .main-header {
        color: #007BFF !important;
        font-size: 2.5em;
        font-weight: 700;
        text-align: center;
        margin-bottom: 10px;
    }
    .sub-header {
        color: #6C757D !important;
        text-align: center;
        font-size: 1.1em;
        margin-bottom: 30px;
    }
</style>
""",
    unsafe_allow_html=True,
)


# 2. Khởi tạo các biến global (Session State) để lưu trữ trạng thái giữa các lần render
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "retriever" not in st.session_state:
    st.session_state.retriever = None
if "bm25_retriever" not in st.session_state:
    st.session_state.bm25_retriever = None
if "documents" not in st.session_state:
    st.session_state.documents = []
if "documents_by_file" not in st.session_state:
    st.session_state.documents_by_file = {}
if "raw_docs" not in st.session_state:
    st.session_state.raw_docs = []
if "uploaded_file_names" not in st.session_state:
    st.session_state.uploaded_file_names = []
if "processed_upload_key" not in st.session_state:
    st.session_state.processed_upload_key = None
if "indexed_chunk_size" not in st.session_state:
    st.session_state.indexed_chunk_size = None
if "indexed_chunk_overlap" not in st.session_state:
    st.session_state.indexed_chunk_overlap = None
if "filtered_retriever_cache" not in st.session_state:
    st.session_state.filtered_retriever_cache = {}
if "confirm_clear_history" not in st.session_state:
    st.session_state.confirm_clear_history = False
if "confirm_clear_vector" not in st.session_state:
    st.session_state.confirm_clear_vector = False
if "uploader_version" not in st.session_state:
    st.session_state.uploader_version = 0



# 4. Menu chức năng bên trái (Sidebar)
with st.sidebar:
    st.markdown("## 📚 Hướng dẫn sử dụng")
    st.markdown(
        """
    1. **Upload** file PDF hoặc DOCX (nhiều file)
    2. **Chờ** hệ thống xử lý tài liệu
    3. **Nhập câu hỏi** và nhận câu trả lời
    """
    )

    st.markdown("---")
    st.markdown("## 📐 Chunk Parameters")
    chunk_size = st.slider("Chunk size", min_value=500, max_value=2000, value=1000, step=100)
    chunk_overlap = st.slider("Chunk overlap", min_value=50, max_value=300, value=200, step=50)

    if st.button("📊 Benchmark Chunks", help="Đo lường các phương án chia nhỏ (30-60s)"):
        if not st.session_state.raw_docs:
            st.warning("⚠️ Vui lòng upload tài liệu trước!")
        else:
            with st.spinner("Đang chạy benchmark (không dùng LLM)..."):
                import pandas as pd

                sizes = [500, 1000, 1500, 2000]
                overlaps = [50, 100, 200]
                results = []
                test_query = "Mục tiêu của dự án là gì?"
                embedder = get_embedder()

                for size in sizes:
                    for overlap in overlaps:
                        if overlap >= size:
                            continue

                        splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap)
                        chunks = splitter.split_documents(st.session_state.raw_docs)
                        if not chunks:
                            continue

                        vector_store = FAISS.from_documents(chunks, embedder)
                        retriever = vector_store.as_retriever(search_kwargs={"k": DEFAULT_TOP_K})
                        docs_res = retriever.invoke(test_query)
                        relevance = sum(
                            1
                            for doc in docs_res
                            if "mục tiêu" in doc.page_content.lower() or "dự án" in doc.page_content.lower()
                        )
                        results.append(
                            {
                                "Size": size,
                                "Overlap": overlap,
                                "Chunks": len(chunks),
                                "Relevance": relevance,
                            }
                        )

                st.markdown("### 📈 Kết quả Benchmark")
                st.dataframe(pd.DataFrame(results), use_container_width=True)

    st.markdown("---")
    st.markdown("## 🔍 Search Mode")
    search_mode = st.selectbox(
        "Chọn phương pháp tìm kiếm:",
        ["Vector Search (FAISS)", "Hybrid (FAISS + BM25)", "Keyword Search (BM25)"],
        index=0,
        help="FAISS nhanh nhất. Hybrid chính xác hơn nhưng chậm hơn.",
    )

    st.markdown("---")
    st.markdown("## 🔄 Re-ranking")
    enable_reranking = st.checkbox(
        "Bật Cross-Encoder Re-ranking",
        value=True,
        help="Re-rank kết quả search bằng Cross-Encoder (chính xác hơn nhưng chậm hơn)",
    )

    st.markdown("---")
    st.markdown("## 🧠 Advanced & Self-RAG")
    enable_query_rewrite = st.checkbox(
        "Bật Query Rewriting",
        value=False,
        help="LLM tự cải thiện độ rõ ràng của câu hỏi (thêm ~20s)",
    )
    enable_multihop = st.checkbox(
        "Bật Multi-hop Reasoning",
        value=False,
        help="Tách câu hỏi phức tạp thành nhiều câu nhỏ để tìm kiếm (thêm ~20s)",
    )
    enable_self_eval = st.checkbox(
        "Bật Self-RAG Loop",
        value=False,
        help="LLM tự đánh giá kết quả, nếu không tốt sẽ thử lại",
    )
    enable_confidence = st.checkbox(
        "Bật Confidence Scoring",
        value=False,
        help="LLM đánh giá độ tin cậy của câu trả lời cuối cùng",
    )

    st.markdown("---")
    st.markdown("## ⚙️ Cấu hình")
    selected_model = st.selectbox(
        "Chọn Model LLM:",
        ["qwen2.5:7b", "qwen2.5:3b", "gemma4:e4b"],
        index=0,
        help="7b: tốt nhất. 3b: nhanh hơn. gemma: có thinking mode.",
    )

    st.markdown(
        f"""
    - **Model**: {selected_model}
    - **Embedding**: MPNet (768-dim)
    - **Vector DB**: FAISS
    """
    )

    st.markdown("## 🌐 Ngôn ngữ")
    st.markdown("Hỗ trợ **Tiếng Việt** và **English**")

    st.markdown("---")
    st.markdown("## 💬 Lịch sử hội thoại")
    if st.session_state.chat_history:
        for index in range(len(st.session_state.chat_history) - 1, -1, -1):
            chat = st.session_state.chat_history[index]
            question_preview = chat["question"]
            if len(question_preview) > 40:
                question_preview = question_preview[:40] + "..."

            with st.expander(f"Câu {index + 1}: {question_preview}"):
                st.markdown(f"**Hỏi:** {chat['question']}")
                st.markdown(f"**Trả lời:** {chat['answer']}")
    else:
        st.markdown("*Chưa có câu hỏi nào*")

    st.markdown("---")
    st.markdown("## 🗑️ Quản lý dữ liệu")

    if st.button("🧹 Xóa lịch sử chat", use_container_width=True):
        st.session_state.confirm_clear_history = True

    if st.session_state.confirm_clear_history:
        st.warning("⚠️ Xóa toàn bộ lịch sử?")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("✅ Xác nhận", key="btn_cf_hist"):
                st.session_state.chat_history = []
                st.session_state.confirm_clear_history = False
                st.rerun()
        with col2:
            if st.button("❌ Hủy", key="btn_cl_hist"):
                st.session_state.confirm_clear_history = False
                st.rerun()

    if st.button("🗄️ Xóa tài liệu đã upload", use_container_width=True):
        st.session_state.confirm_clear_vector = True

    if st.session_state.confirm_clear_vector:
        st.warning("⚠️ Xóa tài liệu? Cần upload lại.")
        col3, col4 = st.columns(2)
        with col3:
            if st.button("✅ Xác nhận", key="btn_cf_vec"):
                clear_document_state()
                st.session_state.chat_history = []
                st.session_state.confirm_clear_vector = False
                st.session_state.uploader_version += 1
                st.rerun()
        with col4:
            if st.button("❌ Hủy", key="btn_cl_vec"):
                st.session_state.confirm_clear_vector = False
                st.rerun()


# 5. Giao diện chính của ứng dụng
st.markdown('<p class="main-header">🤖 SmartDoc AI</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Intelligent Document Q&A System — Hỏi đáp tài liệu thông minh</p>', unsafe_allow_html=True)

uploader_key = f"uploaded_docs_{st.session_state.uploader_version}"
uploaded_files = st.file_uploader(
    "📄 Upload tài liệu PDF hoặc DOCX (có thể chọn nhiều file)",
    type=["pdf", "docx"],
    accept_multiple_files=True,
    help="Chọn 1 hoặc nhiều file PDF/DOCX để hỏi đáp",
    key=uploader_key,
)

if uploaded_files:
    upload_payloads, file_digest = xu_ly_file_upload(uploaded_files)
    current_upload_key = f"{file_digest}:{chunk_size}:{chunk_overlap}"

    if current_upload_key != st.session_state.processed_upload_key:
        if st.session_state.chat_history:
            st.session_state.chat_history = []
            st.info("🔄 Bộ tài liệu hoặc chunk settings đã thay đổi, lịch sử hội thoại đã được làm mới.")

        clear_document_state()

        with st.spinner("📖 Đang đọc tài liệu..."):
            raw_docs, uploaded_names, load_errors = load_raw_documents(upload_payloads)

        for error_message in load_errors:
            st.warning(error_message)

        if raw_docs:
            st.success(f"✅ Đã đọc {len(uploaded_names)} file — tổng {len(raw_docs)} phần!")

            try:
                with st.spinner("✂️ Đang chia nhỏ tài liệu..."):
                    documents, documents_by_file, vector_store, retriever, bm25_retriever = build_indexes(
                        raw_docs,
                        chunk_size,
                        chunk_overlap,
                    )
            except ValueError as exc:
                clear_document_state()
                st.error(f"❌ {exc}")
            else:
                st.session_state.raw_docs = raw_docs
                st.session_state.documents = documents
                st.session_state.documents_by_file = documents_by_file
                st.session_state.vector_store = vector_store
                st.session_state.retriever = retriever
                st.session_state.bm25_retriever = bm25_retriever
                st.session_state.uploaded_file_names = uploaded_names
                st.session_state.filtered_retriever_cache = {}
                st.session_state.processed_upload_key = current_upload_key
                st.session_state.indexed_chunk_size = chunk_size
                st.session_state.indexed_chunk_overlap = chunk_overlap

                st.success(f"✅ Đã tạo {len(documents)} chunks! (size={chunk_size}, overlap={chunk_overlap})")
                st.success("✅ Vector database đã sẵn sàng!")
        else:
            st.error("❌ Không đọc được nội dung nào từ các file đã upload.")

elif st.session_state.documents:
    st.markdown(
        f'<div class="status-box">📚 Đang dùng bộ chỉ mục hiện có cho {len(st.session_state.uploaded_file_names)} file — '
        f'{len(st.session_state.documents)} chunks (size={st.session_state.indexed_chunk_size}, '
        f'overlap={st.session_state.indexed_chunk_overlap}).</div>',
        unsafe_allow_html=True,
    )


if st.session_state.documents:
    uploaded_names = st.session_state.uploaded_file_names
    selected_files = []

    if len(uploaded_names) > 1:
        st.markdown("---")
        selected_files = st.multiselect(
            "🔽 Lọc theo tài liệu (để trống = tìm tất cả):",
            options=uploaded_names,
            default=[],
            help="Search sẽ chỉ chạy trên các file được chọn, không lọc sau retrieval nữa.",
            key=f"file_filter_{st.session_state.processed_upload_key}",
        )

    st.markdown("### 💬 Đặt câu hỏi về tài liệu")

    with st.form(key="question_form", clear_on_submit=False):
        user_input = st.text_input(
            "Nhập câu hỏi của bạn:",
            placeholder="Ví dụ: Nội dung chính của tài liệu này là gì?",
        )
        submit_btn = st.form_submit_button("🚀 Gửi câu hỏi", use_container_width=True)

    if submit_btn and user_input:
        active_retriever = get_active_retriever(search_mode, selected_files)
        if active_retriever is None:
            st.warning("⚠️ Không còn dữ liệu phù hợp để tìm kiếm. Hãy kiểm tra lại bộ lọc tài liệu.")
        else:
            with st.spinner("🔍 Đang xử lý câu hỏi..."):
                llm = OllamaLLM(
                    model=selected_model,
                    num_ctx=4096,
                    num_predict=2048,
                    temperature=0,
                    num_thread=8,
                )

                query_to_search = user_input
                sub_queries = [query_to_search]
                follow_up = la_cau_hoi_tiep_theo(user_input)

                if follow_up and st.session_state.chat_history:
                    with st.spinner("🔄 Viết lại câu hỏi tham chiếu (Conversational RAG)..."):
                        last_question = st.session_state.chat_history[-1]["question"]
                        last_answer = st.session_state.chat_history[-1]["answer"][:200]
                        prompt_followup = f"""Dựa vào lịch sử, viết lại câu hỏi sau thành câu độc lập rõ nghĩa. Chỉ trả về câu hỏi.
Hỏi trước: {last_question}
Đáp trước: {last_answer}
Câu hỏi hiện tại chứa tham chiếu: {user_input}
Câu hỏi độc lập:"""
                        query_to_search = llm.invoke(prompt_followup).strip()
                        sub_queries = [query_to_search]
                        st.info(f"🔄 Follow-up đã viết lại: {query_to_search}")
                elif enable_query_rewrite:
                    with st.spinner("✍️ Đang cải thiện câu hỏi..."):
                        rewrite_prompt = f"""Viết lại câu hỏi sau rõ ràng hơn. Chỉ trả về câu hỏi mới, không giải thích.

Câu hỏi gốc: {user_input}

Câu hỏi cải thiện:"""
                        query_to_search = llm.invoke(rewrite_prompt).strip()
                        sub_queries = [query_to_search]

                if enable_multihop and not follow_up:
                    with st.spinner("🔀 Đang phân tích Multi-hop..."):
                        multihop_prompt = f"""Nếu câu hỏi sau là câu hỏi phức tạp (gồm nhiều phần), hãy tách thành 2-3 câu hỏi phụ. Nếu là câu đơn giản, giữ nguyên. Viết mỗi câu 1 dòng, không giải thích.
Câu hỏi: {query_to_search}
Kết quả:"""
                        multihop_response = llm.invoke(multihop_prompt).strip()
                        multihop_lines = [line.strip() for line in multihop_response.split("\n") if line.strip() and len(line) > 10]
                        if len(multihop_lines) > 1:
                            sub_queries = multihop_lines
                            st.info(f"🔀 Multi-hop: tách thành {len(sub_queries)} truy vấn phụ.")

                relevant_docs = collect_relevant_documents(active_retriever, sub_queries)

                if enable_reranking and len(relevant_docs) > 1:
                    with st.spinner("🔄 Đang re-ranking kết quả..."):
                        try:
                            cross_encoder = get_cross_encoder()
                            pairs = [(query_to_search, doc.page_content) for doc in relevant_docs]
                            scores = cross_encoder.predict(pairs)
                            scored_docs = sorted(zip(relevant_docs, scores), key=lambda pair: pair[1], reverse=True)
                            relevant_docs = [doc for doc, _ in scored_docs[:3]]
                        except Exception as exc:
                            st.warning(f"⚠️ Không thể re-ranking lúc này: {exc}")

                if not relevant_docs:
                    empty_answer = "Không tìm thấy đoạn phù hợp trong tài liệu đã chọn."
                    st.markdown("### 📝 Câu trả lời")
                    st.markdown(f'<div class="answer-box">{empty_answer}</div>', unsafe_allow_html=True)
                    st.session_state.chat_history.append({"question": user_input, "answer": empty_answer})
                else:
                    history_text = build_chat_history_text()
                    context_text = "\n\n".join(doc.page_content for doc in relevant_docs)
                    prompt = build_prompt(kiem_tra_tieng_viet(user_input))
                    prompt_final = prompt.format(
                        context=context_text,
                        question=user_input,
                        chat_history=history_text,
                    )

                    st.markdown("### 📝 Câu trả lời")
                    answer_box = st.empty()
                    answer_text = ""

                    try:
                        for chunk in llm.stream(prompt_final):
                            answer_text += chunk
                            answer_box.markdown(
                                f'<div class="answer-box">⏳ {answer_text}▌</div>',
                                unsafe_allow_html=True,
                            )
                    except Exception:
                        answer_text = llm.invoke(prompt_final)

                    answer_text = bo_qua_phan_think_cua_qwen(answer_text)
                    if not answer_text:
                        answer_text = "Model đã xử lý suy nghĩ nhưng không đưa ra kết luận. Vui lòng thử lại."

                    if enable_self_eval:
                        with st.spinner("🔍 Tự đánh giá (Self-Eval)..."):
                            eval_prompt = f"""Câu trả lời sau có thực sự giải quyết được câu hỏi dựa trên tài liệu không? Chỉ trả về 'Đúng' hoặc 'Sai' và lý do ngắn gọn.
Hỏi: {user_input}
Đáp: {answer_text}
Đánh giá:"""
                            eval_result = llm.invoke(eval_prompt)
                            if "sai" in eval_result.lower()[:30]:
                                retry_prompt = prompt_final + "\nLưu ý: Mở rộng phân tích rõ ràng và chính xác hơn dựa theo document."
                                answer_text = bo_qua_phan_think_cua_qwen(llm.invoke(retry_prompt))
                                if not answer_text:
                                    answer_text = "Không tìm thấy trong tài liệu"
                                st.info("✅ Self-Eval đã yêu cầu trả lời lại một lần.")

                    answer_box.markdown(
                        f'<div class="answer-box">{answer_text}</div>',
                        unsafe_allow_html=True,
                    )

                    st.session_state.chat_history.append(
                        {
                            "question": user_input,
                            "answer": answer_text,
                        }
                    )

                    if enable_query_rewrite and query_to_search != user_input:
                        st.markdown(
                            f'<div class="rewrite-box">✍️ <b>Query Rewriting:</b> "{query_to_search}"</div>',
                            unsafe_allow_html=True,
                        )

                    if enable_confidence:
                        with st.spinner("📊 Đang đánh giá độ tin cậy..."):
                            confidence_prompt = f"""Đánh giá câu trả lời: đúng hay sai so với ngữ cảnh? Cho điểm 0-100. Format: "Điểm: X/100 - lý do"

Ngữ cảnh: {context_text[:600]}
Hỏi: {user_input}
Đáp: {answer_text}

Đánh giá:"""
                            confidence_text = llm.invoke(confidence_prompt)
                            st.markdown(
                                f'<div class="confidence-box">📊 <b>Confidence Score:</b> {confidence_text}</div>',
                                unsafe_allow_html=True,
                            )

                    source_scope = ", ".join(selected_files) if selected_files else "Tất cả tài liệu"
                    st.caption(
                        f"🔍 Search: {search_mode} | Re-ranking: {'Bật' if enable_reranking else 'Tắt'} | "
                        f"Phạm vi: {source_scope} | Chunks: {len(relevant_docs)}"
                    )
                    render_citations(relevant_docs)
