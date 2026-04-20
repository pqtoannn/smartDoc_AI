# SmartDoc AI - Intelligent Document Q&A System

Hệ thống RAG (Retrieval-Augmented Generation) cho phép upload tài liệu PDF/DOCX và đặt câu hỏi thông minh.

## Tech Stack
- **Frontend**: Streamlit
- **Backend**: LangChain + FAISS + Ollama (Qwen2.5:7b)
- **Embedding**: paraphrase-multilingual-mpnet-base-v2 (768-dim)

## Cài đặt nhanh
```bash
# 1. Clone project
git clone [repository-url]
cd Project-LLMs-Rag-Agent

# 2. Tạo virtual environment
python -m venv venv
venv\Scripts\activate

# 3. Cài dependencies
pip install -r requirements.txt

# 4. Cài Ollama + pull model
# Download từ https://ollama.ai
ollama pull qwen2.5:7b

# 5. Chạy ứng dụng
streamlit run app.py
```

## Cấu trúc thư mục
```
Project-LLMs-Rag-Agent/
├── app.py                  # Main application
├── requirements.txt        # Dependencies
├── README.md
├── guide/                  # Hướng dẫn từng phase
├── data/                   # Sample documents
└── documentation/          # LaTeX report
```
