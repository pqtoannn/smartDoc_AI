# SmartDoc AI - Intelligent Document Q&A System

SmartDoc AI là ứng dụng RAG chạy local bằng Streamlit, cho phép upload tài liệu `PDF`/`DOCX`, hỏi đáp theo ngữ cảnh tài liệu, lưu lịch sử chat và thử nghiệm thêm các kỹ thuật như hybrid search, re-ranking và Self-RAG.

## Tính năng chính
- Upload nhiều file `PDF` và `DOCX`
- Chunking tùy chỉnh với benchmark nhanh cho nhiều cấu hình
- Vector search (`FAISS`), keyword search (`BM25`) và hybrid search
- Citation theo trang/file nguồn
- Lịch sử hội thoại, clear history, clear document index
- Multi-document filtering trước retrieval
- Tùy chọn query rewriting, multi-hop, re-ranking, self-eval, confidence scoring

## Cài đặt
```bash
# 1. Tạo virtual environment mới
python -m venv .venv

# 2. Kích hoạt venv
.venv\Scripts\activate

# 3. Cài dependencies
pip install -r requirements.txt

# 4. Cài Ollama + pull model
ollama pull qwen2.5:7b

# 5. Chạy ứng dụng
streamlit run app.py
```

## Ghi chú môi trường
- Không commit `venv/` hoặc `.venv/` vào Git.
- Nên dùng `.venv/` làm môi trường chuẩn cho repo này để tránh lẫn với các virtual environment cũ.
- Nếu dùng model khác trong sidebar, cần pull model đó trước bằng Ollama.
- Lần đầu chạy embedding hoặc cross-encoder có thể tải model về máy nên sẽ chậm hơn.

## Troubleshooting
- Nếu gặp lỗi kiểu `ImportError: DLL load failed while importing _pydantic_core` kèm thông báo `Application Control policy has blocked this file`, đây là chính sách Windows/App Control chặn binary wheel trong môi trường Python, không phải lỗi thiếu package.
- Khi gặp lỗi trên, hãy thử chạy project trong terminal người dùng bình thường hoặc máy/VM không áp policy chặn thư viện native Python.
- Nếu còn một `venv/` cũ không xóa được trên Windows, thường là do đang có tiến trình Python giữ lock; đóng tiến trình đó rồi tạo lại `.venv/`.

## Dữ liệu mẫu và test
- Các script test sẽ tìm file mẫu theo thứ tự:
  1. `data/project_report_final (1).pdf`
  2. `../read_pdf/project_report_final (1).pdf`
- Nếu muốn chạy test ổn định trong repo, hãy copy sample PDF vào thư mục `data/`.

## Chạy test script
```bash
python test_ollama.py
python test_cli.py
python test_smartdoc.py
python test_comprehensive.py
```

## Cấu trúc thư mục
```text
Project-LLMs-Rag-Agent/
├── app.py
├── requirements.txt
├── requirements_simplified.txt
├── guide/
├── data/
├── documentation/
├── test_cli.py
├── test_ollama.py
├── test_smartdoc.py
└── test_comprehensive.py
```
