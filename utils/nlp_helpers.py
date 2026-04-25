import re
import streamlit as st
from langchain_community.embeddings import HuggingFaceEmbeddings
from sentence_transformers import CrossEncoder
from langchain.prompts import PromptTemplate

# File chứa các model và hàm AI chuyên biệt

EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"

@st.cache_resource(show_spinner=False)
def get_embedder():
    # Khởi tạo mô hình Embedding
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

@st.cache_resource(show_spinner=False)
def get_cross_encoder():
    # Khởi tạo Cross-Encoder model (dùng Re-ranking)
    return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

def bo_qua_phan_think_cua_qwen(text):
    # Xoá chuỗi suy nghĩ <think> của model
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

def tokenize_text(text):
    # Hàm tách từ cho BM25
    return re.findall(r"\w+", text.lower(), flags=re.UNICODE)

def kiem_tra_tieng_viet(text):
    # Kiểm tra xem text có phải tiếng Việt hay không
    lowered = text.lower()
    vietnamese_chars = "àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ"
    common_markers = [" là ", " của ", " trong ", " tài liệu ", " không ", " như thế nào "]
    return any(char in lowered for char in vietnamese_chars) or any(marker in f" {lowered} " for marker in common_markers)

def la_cau_hoi_tiep_theo(text):
    # Kiểm tra logic câu hỏi nối tiếp (follow-up)
    lowered = text.lower()
    tokens = set(tokenize_text(text))
    single_word_markers = {"nó", "this", "that", "it", "they", "he", "she", "them", "họ", "chúng"}
    phrase_markers = ["cái đó", "điều đó", "điều này", "phần đó", "mục đó", "theo đó", "phần này"]

    if any(marker in tokens for marker in single_word_markers):
        return True

    return any(
        re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", lowered, flags=re.UNICODE)
        for phrase in phrase_markers
    )

def build_prompt(is_vietnamese):
    # Hàm sinh prompt tuỳ theo ngôn ngữ
    if is_vietnamese:
        template = """Bạn là trợ lý AI trả lời câu hỏi dựa trên tài liệu. QUAN TRỌNG:
- CHỈ dựa vào ngữ cảnh bên dưới, KHÔNG suy đoán hay bịa thêm thông tin
- Trả lời hoàn toàn bằng TIẾNG VIỆT, rõ ràng, có cấu trúc
- Nếu ngữ cảnh không chứa câu trả lời, nói: "Không tìm thấy trong tài liệu"
- Trích dẫn thông tin cụ thể từ ngữ cảnh khi trả lời

Lịch sử hội thoại:
{chat_history}

Ngữ cảnh từ tài liệu:
{context}

Câu hỏi: {question}

Trả lời:"""
    else:
        template = """You are an AI assistant answering questions based on documents. IMPORTANT:
- ONLY use the context below, do NOT guess or fabricate information
- Be clear, structured, and accurate
- If the context does not contain the answer, say: "Not found in document"
- Cite specific information from the context

Conversation history:
{chat_history}

Document context:
{context}

Question: {question}

Answer:"""

    return PromptTemplate(
        template=template,
        input_variables=["context", "question", "chat_history"],
    )
