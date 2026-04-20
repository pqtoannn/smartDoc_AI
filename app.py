# 1.import libraries
import streamlit as st
from langchain_community.document_loaders import PDFPlumberLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaLLM
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

# 2. Streamlit page + css 
# Cau hinh trang
st.set_page_config(
    page_title="SmartDoc AI",
    layout="wide"
)

#Custom css
st.markdown("""
<style>
    /* Force light mode */
    .stApp {
        background-color: #F8F9FA !important;
    }

    /* Main content text */
    .main p, .main span, .main label, .main div {
        color: #212529 !important;
    }
    .main h1, .main h2, .main h3, .main h4 {
        color: #212529 !important;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #2C2F33 !important;
    }
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] div,
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] li,
    [data-testid="stSidebar"] strong,
    [data-testid="stSidebar"] em {
        color: #FFFFFF !important;
    }

    /* Text input */
    .stTextInput input {
        background-color: #FFFFFF !important;
        color: #212529 !important;
        border: 1px solid #CED4DA !important;
    }
    .stTextInput input::placeholder {
        color: #6C757D !important;
    }

    /* Answer container */
    .answer-box {
        background-color: #FFFFFF;
        border-left: 4px solid #007BFF;
        padding: 20px;
        border-radius: 8px;
        margin: 10px 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        color: #212529 !important;
    }

    /* Success message */
    .stSuccess p, [data-testid="stAlert"] p {
        color: #155724 !important;
    }

    /* Header styling */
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
""", unsafe_allow_html=True)


# 3. sidebar 
with st.sidebar:
    st.markdown("## 📚 Hướng dẫn sử dụng")
    st.markdown("""
    1. **Upload** file PDF ở khu vực chính
    2. **Chờ** hệ thống xử lý tài liệu
    3. **Nhập câu hỏi** và nhận câu trả lời
    """)

    st.markdown("---")
    st.markdown("## ⚙️ Cấu hình hệ thống")
    st.markdown(f"""
    - **Model**: Qwen2.5:7b
    - **Embedding**: MPNet (768-dim)
    - **Vector DB**: FAISS
    - **Chunk size**: 1000
    - **Chunk overlap**: 100
    """)

    st.markdown("---")
    st.markdown("## 🌐 Ngôn ngữ")
    st.markdown("Hỗ trợ **Tiếng Việt** và **English**")

# 4. main area 
st.markdown('<p class="main-header">🤖 SmartDoc AI</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Intelligent Document Q&A System — Hỏi đáp tài liệu thông minh</p>', unsafe_allow_html=True)

# File uploader
uploaded_file = st.file_uploader(
    "📄 Upload tài liệu PDF",
    type=["pdf"],
    help="Chọn file PDF để bắt đầu hỏi đáp"
)

# 5. document processing
if uploaded_file is not None:
    import tempfile
    import os

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        tmp_path = tmp_file.name

    with st.spinner("📖 Đang đọc tài liệu PDF..."):
        loader = PDFPlumberLoader(tmp_path)
        docs = loader.load()
        st.success(f"✅ Đã đọc {len(docs)} trang!")

    with st.spinner("✂️ Đang chia nhỏ tài liệu..."):
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=100
        )
        documents = text_splitter.split_documents(docs)
        st.success(f"✅ Đã tạo {len(documents)} chunks!")

    with st.spinner("🔢 Đang tạo embeddings... (lần đầu sẽ tải model ~420MB)"):
        embedder = HuggingFaceEmbeddings(
            model_name="sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        vector_store = FAISS.from_documents(documents, embedder)
        retriever = vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 3}
        )
        st.success("✅ Vector database đã sẵn sàng!")

    os.unlink(tmp_path)

    # 6. question + rag chain
    st.markdown("---")
    st.markdown("### 💬 Đặt câu hỏi về tài liệu")

    user_input = st.text_input(
        "Nhập câu hỏi của bạn:",
        placeholder="Ví dụ: Nội dung chính của tài liệu này là gì?"
    )

    if user_input:
        with st.spinner("🔍 Đang xử lý câu hỏi..."):
            vietnamese_chars = 'àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ'
            is_vietnamese = any(char in user_input.lower() for char in vietnamese_chars)

            if is_vietnamese:
                prompt_text = """Sử dụng ngữ cảnh sau đây để trả lời câu hỏi.
Nếu bạn không biết câu trả lời, hãy nói là bạn không biết.
Trả lời ngắn gọn và chính xác bằng tiếng Việt.

Ngữ cảnh: {context}

Câu hỏi: {question}

Trả lời:"""
            else:
                prompt_text = """Use the following context to answer the question.
If you don't know the answer, just say you don't know.
Keep the answer concise and accurate.

Context: {context}

Question: {question}

Answer:"""

            prompt = PromptTemplate(
                template=prompt_text,
                input_variables=["context", "question"]
            )

            llm = OllamaLLM(model="qwen2.5:7b")

            qa_chain = RetrievalQA.from_chain_type(
                llm=llm,
                chain_type="stuff",
                retriever=retriever,
                chain_type_kwargs={"prompt": prompt},
                return_source_documents=True
            )

            result = qa_chain.invoke({"query": user_input})

            # 7. display answer
            st.markdown("### 📝 Câu trả lời")
            st.markdown(
                f'<div class="answer-box">{result["result"]}</div>',
                unsafe_allow_html=True
            )

            with st.expander("📄 Xem nguồn tham khảo"):
                for i, doc in enumerate(result["source_documents"]):
                    st.markdown(f"**Chunk {i+1}** (Trang {doc.metadata.get('page', 'N/A') + 1}):")
                    st.text(doc.page_content[:300] + "...")
                    st.markdown("---")