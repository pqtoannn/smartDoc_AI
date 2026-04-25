import hashlib
import os
import tempfile
from datetime import datetime

import streamlit as st
from langchain_community.document_loaders import Docx2txtLoader, PDFPlumberLoader
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.retrievers import EnsembleRetriever

from utils.nlp_helpers import get_embedder

DEFAULT_TOP_K = 5

def xu_ly_file_upload(uploaded_files):
    # Hàm xử lý upload file sinh mã hash chống trùng lặp
    payloads = []
    digest = hashlib.sha256()

    for uploaded_file in uploaded_files:
        content = uploaded_file.getvalue()
        extension = os.path.splitext(uploaded_file.name)[1].lower().lstrip(".")
        payloads.append(
            {
                "name": uploaded_file.name,
                "extension": extension,
                "content": content,
            }
        )

        digest.update(uploaded_file.name.encode("utf-8"))
        digest.update(str(len(content)).encode("utf-8"))
        digest.update(content)

    return payloads, digest.hexdigest()

def clear_document_state():
    # Hàm xoá bộ nhớ vector cũ
    st.session_state.vector_store = None
    st.session_state.retriever = None
    st.session_state.bm25_retriever = None
    st.session_state.documents = []
    st.session_state.documents_by_file = {}
    st.session_state.raw_docs = []
    st.session_state.uploaded_file_names = []
    st.session_state.processed_upload_key = None
    st.session_state.indexed_chunk_size = None
    st.session_state.indexed_chunk_overlap = None
    st.session_state.filtered_retriever_cache = {}

def load_raw_documents(file_payloads):
    # Đọc nội dung gốc từ file PDF, Docx
    all_docs = []
    uploaded_names = []
    errors = []

    for payload in file_payloads:
        suffix = f".{payload['extension']}" if payload["extension"] else ""
        tmp_path = None

        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
                tmp_file.write(payload["content"])
                tmp_path = tmp_file.name

            if payload["extension"] == "pdf":
                loader = PDFPlumberLoader(tmp_path)
            elif payload["extension"] == "docx":
                loader = Docx2txtLoader(tmp_path)
            else:
                errors.append(f"❌ Không hỗ trợ file: {payload['name']}")
                continue

            loaded_docs = loader.load()
            docs = []
            empty_sections = 0
            upload_time = datetime.now().strftime("%Y-%m-%d %H:%M")

            for doc in loaded_docs:
                if not doc.page_content or not doc.page_content.strip():
                    empty_sections += 1
                    continue

                doc.metadata["file_name"] = payload["name"]
                doc.metadata["file_type"] = payload["extension"].upper()
                doc.metadata["upload_time"] = upload_time
                docs.append(doc)

            if empty_sections > 0:
                errors.append(f"⚠️ {payload['name']}: bỏ qua {empty_sections} phần không trích xuất được nội dung.")

            if not docs:
                errors.append(
                    f"❌ {payload['name']}: không trích xuất được văn bản. File có thể là scan/image-only hoặc nội dung rỗng."
                )
                continue

            all_docs.extend(docs)
            uploaded_names.append(payload["name"])
        except Exception as exc:
            errors.append(f"❌ Lỗi khi đọc {payload['name']}: {exc}")
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)

    return all_docs, uploaded_names, errors

def build_indexes(raw_docs, chunk_size, chunk_overlap):
    # Chunking tài liệu và build index vào VectorStore (FAISS, BM25)
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    documents = text_splitter.split_documents(raw_docs)
    documents = [doc for doc in documents if doc.page_content and doc.page_content.strip()]

    if not documents:
        raise ValueError("Không thể tạo chunks từ tài liệu hiện tại. Hãy kiểm tra lại file upload.")

    documents_by_file = {}
    for doc in documents:
        file_name = doc.metadata.get("file_name", "Không rõ")
        documents_by_file.setdefault(file_name, []).append(doc)

    vector_store = FAISS.from_documents(documents, get_embedder())
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": DEFAULT_TOP_K},
    )

    bm25_retriever = BM25Retriever.from_documents(documents)
    bm25_retriever.k = DEFAULT_TOP_K

    return documents, documents_by_file, vector_store, retriever, bm25_retriever

def get_selected_documents(selected_files):
    # Hàm lấy tài liệu theo bộ lọc của user
    if not selected_files:
        return st.session_state.documents

    selected_documents = []
    for file_name in selected_files:
        selected_documents.extend(st.session_state.documents_by_file.get(file_name, []))
    return selected_documents

def get_retriever_bundle(selected_files):
    # Hàm đóng gói và cache công cụ tìm kiếm
    cache_key = tuple(sorted(selected_files)) if selected_files else ("__all__",)

    if cache_key == ("__all__",):
        if st.session_state.retriever is None or st.session_state.bm25_retriever is None:
            return None
        return {
            "vector_store": st.session_state.vector_store,
            "retriever": st.session_state.retriever,
            "bm25_retriever": st.session_state.bm25_retriever,
            "documents": st.session_state.documents,
        }

    cached_bundle = st.session_state.filtered_retriever_cache.get(cache_key)
    if cached_bundle is not None:
        return cached_bundle

    selected_documents = get_selected_documents(selected_files)
    if not selected_documents:
        return None

    vector_store = FAISS.from_documents(selected_documents, get_embedder())
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": DEFAULT_TOP_K},
    )

    bm25_retriever = BM25Retriever.from_documents(selected_documents)
    bm25_retriever.k = DEFAULT_TOP_K

    bundle = {
        "vector_store": vector_store,
        "retriever": retriever,
        "bm25_retriever": bm25_retriever,
        "documents": selected_documents,
    }
    st.session_state.filtered_retriever_cache[cache_key] = bundle
    return bundle

def get_active_retriever(search_mode, selected_files):
    # Load Retriever dựa trên chế độ search (Hybrid, Vector, Keyword)
    bundle = get_retriever_bundle(selected_files)
    if bundle is None:
        return None

    if search_mode == "Vector Search (FAISS)":
        return bundle["retriever"]
    if search_mode == "Keyword Search (BM25)":
        return bundle["bm25_retriever"]

    return EnsembleRetriever(
        retrievers=[bundle["retriever"], bundle["bm25_retriever"]],
        weights=[0.5, 0.5],
    )

def collect_relevant_documents(active_retriever, sub_queries, limit=DEFAULT_TOP_K):
    # Quét dọn relevant chunks cho nhiều truy vấn con
    relevant_docs = []
    seen_keys = set()

    for sub_query in sub_queries:
        for doc in active_retriever.invoke(sub_query):
            key = (
                doc.metadata.get("file_name", ""),
                doc.metadata.get("page", -1),
                doc.page_content,
            )
            if key in seen_keys:
                continue

            relevant_docs.append(doc)
            seen_keys.add(key)

    return relevant_docs[:limit]

def build_chat_history_text():
    # Hàm ghép history làm ngữ cảnh cho prompt trò chuyện
    recent_history = st.session_state.chat_history[-2:]
    history_lines = []

    for chat in recent_history:
        answer = chat["answer"]
        if len(answer) > 150:
            answer = answer[:150] + "..."
        history_lines.append(f"Hỏi: {chat['question']}\nĐáp: {answer}")

    return "\n".join(history_lines) if history_lines else "(Chưa có)"
