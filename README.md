# 🤖 Trợ lý AI Nội bộ, Phân tích Dữ liệu & Sàng lọc CV Tuyển dụng (Enterprise AI Assistant, Data Analytics & CV Screener)

Hệ thống Trí tuệ Nhân tạo Doanh nghiệp toàn diện theo mô hình **Clean Architecture**, tích hợp 4 phân hệ cốt lõi:
1. **Hỏi - Đáp Tri thức Nội bộ (RAG Engine)**: Sử dụng kiến trúc lưu trữ kép (**ChromaDB Persistent Storage** cục bộ hoặc **PostgreSQL + `pgvector`** trên Neon/Vercel), **Multilingual Embedding (Tiếng Việt — HuggingFace / Gemini / OpenAI)**, **Hybrid Search (BM25 + Dense Vector)**, **Neighbor Chunk Expansion (Mở rộng ngữ cảnh liên hoàn theo Điều luật)**, **Document Ingestion Pipeline** chống nạp trùng lặp (SHA-256) hỗ trợ tải tệp lớn phân mảnh qua **Vercel Blob**, bộ nhớ hội thoại (`session_id`), streaming thời gian thực qua **Server-Sent Events (SSE)** và giao diện chat **ReactJS + TypeScript + Tailwind CSS phong cách Google Gemini**.
2. **Phân tích Dữ liệu Doanh thu / Bảng lương & Biểu đồ Trực quan (Data Analytics Engine)**: Cho phép tải trực tiếp tệp dữ liệu `.xlsx`, `.xls`, `.csv` vào khung chat theo từng phiên (`session_id`), đọc siêu tốc qua `python-calamine` & `openpyxl`, tự động nhận diện tiêu đề gộp 2 tầng, đánh giá công thức Excel không có cache (`=SUM`, `=SUMIF`, `=ROUND`, tham chiếu liên sheet), tính các chỉ số KPI tổng kết, xếp hạng Top N, lọc điều kiện, đính chính cột thiếu và sinh biểu đồ tương tác (**Cột, Đường, Tròn** bằng Recharts) ngay trong câu trả lời qua sự kiện SSE `analytics`.
3. **Sàng lọc CV Tuyển dụng Thông minh (CV Screening Core & HR Dashboard)**: Tự động trích xuất hồ sơ ứng viên từ đa định dạng (`.pdf`, `.docx`, `.txt`, `.md`), đối chiếu đa tiêu chí có trọng số, **chống ảo giác tuyệt đối (Anti-Hallucination Guard)** bằng cách chỉ công nhận khi có bằng chứng trích xuất trực tiếp từ CV, hỗ trợ sàng lọc theo lô (**Batch Processing**), tự động xếp hạng ứng viên, sinh bản tóm tắt dành cho HR (**Executive Summary**) và gợi ý câu hỏi phỏng vấn có trọng tâm.
4. **Phỏng vấn Trực tiếp cùng AI (Live AI Interview)**: Phòng họp kiểu Google Meet (LiveKit/WebSocket) với 2 chế độ **AI chủ trì** hoặc **HR + AI Copilot**; AI hiểu ngữ nghĩa câu trả lời bằng LLM (xử lý lạc đề, yêu cầu đọc lại câu hỏi, lời lẽ thiếu nghiêm túc, hỏi đào sâu), giọng đọc tiếng Việt ổn định (Edge TTS + fallback gTTS), chấm điểm live cho HR và **chống gian lận** (toàn màn hình bắt buộc, cảnh báo chuyển tab 2 lần, phát hiện paste, camera AI MediaPipe).

---

## 🏗️ Kiến trúc Tổng thể Hệ thống (Clean Architecture)

```
                                    +-------------------------------------------------------------------+
                                    |     ReactJS + TypeScript Frontend (frontend/)                     |
                                    |  [💬 Hỏi đáp Gemini & 📊 Phân tích Dữ liệu (Recharts)]           |
                                    |  [📋 Sàng lọc CV HR Dashboard]                                    |
                                    +---------------------------------+---------------------------------+
                                                                      |
                                                                      | HTTP REST / SSE (EventSource)
                                                                      v
+-----------------------------------------------------------------------------------------------------------------------+
| FastAPI API Layer (server.py / main.py / api/)                                                                        |
|                                                                                                                       |
|  [POST /api/v1/chat/stream]     [POST /api/v1/analytics/upload]     [POST /api/v1/cv/screen] (Batch)                 |
|  [POST /api/v1/chat]            [POST /api/v1/analytics/analyze | /export/xlsx] [POST /api/v1/cv/screen-text]         |
|  [GET /api/v1/sessions]         [GET/DEL /api/v1/analytics/datasets/{session_id}] [GET /api/v1/cv/sample-criteria]    |
|  [GET/POST /api/v1/llm/config]  [POST /api/v1/documents/upload | GET /stats | GET/DEL /chunks | POST /reset]         |
|               |                                |                                   |                                  |
+---------------|--------------------------------|-----------------------------------|----------------------------------+
                |                                |                                   |
                v                                v                                   v
+-------------------------------+   +---------------------------+   +---------------------------------------------------+
| TẦNG CHAT, ROUTER & ANALYTICS |   | TẦNG XỬ LÝ TÀI LIỆU       |   | TẦNG SÀNG LỌC CV TUYỂN DỤNG (CV Screening Core)  |
| (services/ & rag/)            |   | (documents/)              |   | (services/cv_screener.py & core/cv_schemas.py)   |
|                               |   |                           |   |                                                   |
| +---------------------------+ |   | +-----------------------+ |   | +-----------------------------------------------+ |
| | RAGCoordinator            | |   | | Loader Factory        | |   | | CVPreprocessor                                | |
| | - Intent Router           | |   | | (.pdf/.docx/.txt/     | |   | | - Đọc tệp/text, chuẩn hóa & phân loại mục     | |
| |   (RAG vs Analytics)      | |   | |  .csv/.md)            | |   | +-----------------------+-----------------------+ |
| | - MemoryManager (Sessions)| |   | +-----------+-----------+ |   |                         |                         |
| | - OutputParser (Citations)| |   |             |             |   |                         v                         |
| +------+-------------+------+ |   |             v             |   | +-----------------------------------------------+ |
|        |             |        |   | +-----------------------+ |   | | CVExtractor                                   | |
|        |             +------->|   | | TextCleaner & Hasher  | |   | | - Bóc tách Info, Skills, Exp, Edu             | |
|        |   (Analytics Stream) |   | | - SHA-256 & Dedup     | |   | +-----------------------+-----------------------+ |
|        |   RevenueAnalyticsSvc|   | +-----------+-----------+ |   |                         |                         |
|        |   - ExcelFormulaEval |   |             |             |   |                         v                         |
|        |   - DatasetStore     |   |             v             |   | +-----------------------------------------------+ |
|        |   - ExcelReportExport|   | +-----------------------+ |   | | CVScorer (Anti-Hallucination Guard)           | |
|        v                      |   | | Splitter & Ingestion  | |   | | - Đối chiếu JobCriteria, tính điểm trọng số   | |
| +---------------------------+ |   | | - Nạp vào ChromaDB    | |   | | - Bắt buộc bằng chứng trích xuất từ CV        | |
| | CleanRAGCore & Retriever  | |   | +-----------------------+ |   | +-----------------------+-----------------------+ |
| | (Hybrid BM25 + Vector)    |<----+                           |   |                         |                         |
| +-------------+-------------+ |                               |   |                         |                         |
|               |               |                               |   |                         v                         |
|               v               |                               |   | +-----------------------------------------------+ |
| +---------------------------+ |                               |   | | CVSummarizer                                  | |
| | ChromaVectorStoreManager  | |                               |   | | - Sinh tóm tắt HR, điểm mạnh, điểm thiếu      | |
| | (Persistent tại ./data)   | |                               |   | | - Gợi ý câu hỏi phỏng vấn đào sâu             | |
| +---------------------------+ |                               |   | +-----------------------------------------------+ |
+-------------------------------+                               +---+---------------------------------------------------+
```

---

## 📂 Cấu trúc Thư mục Chi tiết

```text
├── core/                                # Cấu hình tập trung & Schemas dữ liệu chuẩn
│   ├── __init__.py
│   ├── analytics_schemas.py             # Schemas: DatasetProfile, KPIMetric, ChartSpec, AnalyticsPayload, AnalyticsExportRequest
│   ├── auth_schemas.py                  # Schemas: RegisterRequest, LoginRequest, ChangePasswordRequest, UserPublic, AuthResponse
│   ├── config.py                        # Pydantic Settings đọc biến môi trường từ .env (Local & Cloud PostgreSQL/Vercel)
│   ├── cv_schemas.py                    # Schemas: JobCriteria, Profile, CriterionEvaluation, CVScreeningResult
│   ├── db.py                            # UnifiedConnection trừu tượng hóa SQLite (WAL) cục bộ & PostgreSQL (Neon/psycopg)
│   ├── exceptions.py                    # Phân cấp Domain Exceptions: RAG, Analytics & CV Screening
│   └── interview_schemas.py             # Schemas: phòng họp phỏng vấn, transcript, chấm điểm live & báo cáo HR
│
├── documents/                           # Pipeline nạp, băm mã & tiền xử lý tài liệu
│   ├── __init__.py
│   ├── cv_preprocessor.py               # Tiền xử lý, chuẩn hóa nội dung hồ sơ CV (.pdf, .docx, .txt, .md)
│   ├── hasher.py                        # Băm SHA-256 tệp/chunk, sinh deterministic ID & chống nạp trùng lặp
│   ├── loader_factory.py                # Factory tự động đọc các định dạng: .pdf, .docx, .txt, .csv, .md
│   ├── text_cleaner.py                  # Loại bỏ header/footer lặp trang PDF, chuẩn hóa Unicode NFC & khoảng trắng
│   ├── splitter.py                      # Structure-Aware Splitter (Chương/Điều/Khoản + clause_id) & Recursive Splitter
│   └── ingestion.py                     # DocumentIngestionPipeline (clean -> hash -> split -> deduplicate)
│
├── rag/                                 # Vector Store, Retriever & RAG Engine
│   ├── __init__.py
│   ├── vector_store.py                  # ChromaDB Persistent Storage & Multi-Provider Embedding Manager (HF/Gemini/OpenAI/Local)
│   ├── pg_vector_store.py               # Adapter PostgreSQL + pgvector (Neon/Vercel) tương thích 100% giao diện ChromaDB
│   ├── retriever.py                     # Advanced Retriever (similarity, hybrid, mmr, threshold)
│   ├── prompts.py                       # Anti-Hallucination Prompt & Professional Synthesis Formatting
│   └── engine.py                        # CleanRAGCore thực thi BaseRAGCore (LLM Streaming SSE & Sync)
│
├── api/                                 # Tầng giao tiếp HTTP & Server-Sent Events (FastAPI)
│   ├── __init__.py
│   ├── analytics_routes.py              # Router Phân tích Dữ liệu: /analytics/upload, /datasets, /analyze, /export/xlsx
│   ├── auth_routes.py                   # Router Xác thực: /auth/register, /login, /me, /change-password, /logout
│   ├── interview_routes.py              # Router Phỏng vấn AI: tạo phòng, join token, WebSocket live & báo cáo
│   ├── routes.py                        # Router Hỏi - Đáp: /chat, /chat/stream, /chat/stop, /sessions (PATCH/DELETE)
│   ├── ingest_routes.py                 # Router Quản lý Tài liệu: /upload, /upload-chunk, /upload-complete, /stats, /chunks, /reset
│   ├── cv_routes.py                     # Router Sàng lọc CV: /cv/screen (Batch), /cv/screen-text, /cv/sample-criteria
│   └── schemas.py                       # Pydantic Schemas xác thực dữ liệu đầu vào/ra
│
├── services/                            # Tầng nghiệp vụ điều phối phiên & logic nghiệp vụ
│   ├── __init__.py
│   ├── auth_service.py                  # Xác thực JWT HS256 (stdlib) + băm PBKDF2-HMAC-SHA256 & SQLite Users
│   ├── chat_stream_manager.py           # Quản lý tác vụ SSE streaming chạy ngầm độc lập khỏi kết nối client
│   ├── cv_screener.py                   # CV Screening Core: trích xuất, chống ảo giác & câu hỏi phỏng vấn cá nhân hóa theo CV
│   ├── excel_formula_evaluator.py       # Đọc metadata Excel gộp ô & đánh giá công thức không có cache (=SUM, =SUMIF, =ROUND)
│   ├── excel_report_exporter.py         # Xuất báo cáo chuẩn .xlsx (KPI, bảng tổng hợp, biểu đồ Excel gốc & dữ liệu gốc làm sạch)
│   ├── interview_evaluator.py           # AI Phỏng vấn: LLM hiểu ngữ nghĩa (intent/action), chấm điểm live, chống đọc AI & báo cáo HR
│   ├── interview_speech.py              # TTS (Edge retry -> gTTS fallback, LRU cache) & STT (Deepgram / Whisper / Gemini Audio)
│   ├── interview_store.py               # SQLite lưu phòng họp, transcript, sự kiện giám sát & báo cáo phỏng vấn
│   ├── livekit_service.py               # Ký LiveKit AccessToken (JWT HS256) phân quyền HR / Ứng viên
│   ├── memory.py                        # MemoryManager: Lịch sử hội thoại SQLite bền vững theo (owner_id, session_id)
│   ├── output_parser.py                 # Bóc tách câu trả lời, Source Citations & SSE event analytics
│   ├── rag_coordinator.py               # Bộ điều phối chính: Intent Router (RAG vs Analytics), Memory & SSE
│   ├── rag_core_interface.py            # Interface chuẩn BaseRAGCore & DefaultInternalRAGCore fallback
│   ├── revenue_analytics.py             # Engine Phân tích Dữ liệu Doanh thu / Bảng lương & Sinh KPI/Biểu đồ
│   └── revenue_dataset_store.py         # Lưu trữ an toàn DataFrame/DatasetProfile theo từng session_id
│
├── tests_rag/                           # Bộ kiểm thử tự động toàn diện (104 test cases)
│   ├── test_auth_and_isolation.py       # Kiểm thử đăng ký/đăng nhập & cô lập lịch sử chat/Vector DB/Analytics theo user
│   ├── test_background_chat_stream.py   # Kiểm thử chạy ngầm SSE streaming, song song đa phiên & POST /chat/stop
│   ├── test_excel_export.py             # Kiểm thử xuất báo cáo chuẩn .xlsx (4 sheet, biểu đồ, chống formula injection & API)
│   ├── test_interview.py                # Kiểm thử Phỏng vấn AI: LiveKit token, chấm điểm live, intent LLM, TTS fallback & rời phòng
│   ├── test_revenue_analytics.py        # Kiểm thử Parser số/ngày, công thức Excel, bảng lương gộp, Ecommerce 5Q & Analytics API
│   ├── test_rag_advanced.py             # Kiểm thử Structural Chunking, Retrieval Chương/Điều/Khoản, Token Budget & SSE
│   ├── test_cv_api.py                   # Kiểm thử các API Endpoints Sàng lọc CV (Batch ranking, upload, validation)
│   ├── test_cv_screening.py             # Kiểm thử phân hệ Sàng lọc CV, Chống ảo giác & Báo cáo HR
│   ├── test_core_rag_ingestion.py       # Kiểm thử Ingestion, Hasher, Splitter, ChromaDB, Retriever, Anti-Hallucination
│   ├── test_api_endpoints.py            # Kiểm thử các API Endpoints RAG Chat & SSE Streaming
│   ├── test_rag_coordinator.py          # Kiểm thử bộ điều phối RAGCoordinator
│   ├── test_memory.py                   # Kiểm thử quản lý bộ nhớ phiên & sliding window
│   └── test_output_parser.py            # Kiểm thử trích xuất citations và định dạng SSE
│
├── frontend/                            # Giao diện ReactJS + TypeScript + Tailwind CSS (Vite)
│   ├── src/
│   │   ├── components/
│   │   │   ├── AuthView.tsx             # Màn hình Đăng nhập / Đăng ký (bắt buộc auth, giữ link /join/... công khai)
│   │   │   ├── Sidebar.tsx              # Thanh điều hướng Gemini-style + Gần đây (có icon đang trả lời ngầm) & Tài khoản
│   │   │   ├── ChatView.tsx             # Màn hình Hỏi - Đáp Tri thức Nội bộ & Đính kèm tệp Excel/CSV
│   │   │   ├── RevenueChartPanel.tsx    # Hiển thị KPI Cards, Biểu đồ Recharts (Bar/Line/Pie), Ghi chú & nút xuất Excel (.xlsx)
│   │   │   ├── CVScreeningView.tsx      # Dashboard Sàng lọc CV (Batch Drag&Drop, Text, Ranking, Tóm tắt HR)
│   │   │   ├── InterviewView.tsx        # Quản lý phòng phỏng vấn AI của HR (tạo phòng, link mời, vào phòng)
│   │   │   ├── InterviewRoom.tsx        # Phòng họp kiểu Google Meet: transcript, chấm điểm live, fullscreen & cảnh báo chuyển tab
│   │   │   └── CandidateJoinPage.tsx    # Trang công khai cho Ứng viên /join/{room_id}?token=...
│   │   ├── hooks/
│   │   │   ├── useAuth.ts               # Quản lý phiên đăng nhập JWT, auto-check /auth/me & đăng xuất
│   │   │   ├── useChatStream.ts         # Quản lý đa phiên hội thoại, chạy ngầm SSE, dataset_id & khôi phục lịch sử
│   │   │   ├── useVectorStore.ts        # Quản lý thống kê, nạp & xóa chunks Vector DB
│   │   │   ├── useCVScreening.ts        # Quản lý tiêu chí mẫu & kết quả sàng lọc CV
│   │   │   ├── useSpeechInterview.ts    # STT (nộp khi bấm nút, không giới hạn im lặng) & phát TTS chống chồng tiếng
│   │   │   └── useProctoringMonitor.ts  # Chống gian lận: fullscreen, đếm chuyển tab (2 cảnh báo), paste, MediaPipe Face
│   │   ├── services/
│   │   │   └── api.ts                   # Lớp HTTP/SSE API Client kết nối FastAPI Backend
│   │   └── types/
│   │       └── api.ts                   # Định nghĩa TypeScript interfaces cho API (Chat, Analytics, CV)
│   ├── vite.config.ts                   # Cấu hình Vite & proxy /api -> http://127.0.0.1:8000
│   ├── Dockerfile                       # Multi-stage build ReactJS + Nginx reverse proxy SSE
│   ├── nginx.conf                       # Cấu hình Nginx SPA + reverse proxy /api -> backend:8000
│   └── package.json                     # Dependencies Frontend (React, TypeScript, Tailwind CSS, Recharts)
├── docs_sample/
│   └── doanh_thu_mau_2025.csv           # Tệp dữ liệu doanh thu mẫu phục vụ kiểm thử phân tích
├── server.py                            # Khởi tạo FastAPI App, CORS, Lifespan & Mount Routers
├── main.py                              # Điểm khởi chạy FastAPI Backend (Uvicorn port 8000, reload=True)
├── Dockerfile.backend                   # Image FastAPI Backend (Python 3.11-slim + tùy chọn PyTorch CPU / Lightweight)
├── docker-compose.yml                   # Điều phối backend (8000), frontend (5173), livekit (7880) & ollama tùy chọn
├── docker-compose.prod.yml              # Cấu hình mở rộng chạy Production kèm Caddy Reverse Proxy SSL HTTPS
├── vercel.json                          # Cấu hình Vercel Services Full-stack (Frontend Vite + Backend FastAPI Python)
├── render.yaml                          # Blueprint triển khai Docker Backend trên Render (tối ưu Gemini Embedding)
├── railway.json                         # Cấu hình triển khai Docker Backend trên Railway
├── .dockerignore                        # Loại trừ .env, .venv, data/, node_modules, tests/ khi build Docker
├── .vercelignore                        # Loại trừ thư mục test, docs, dữ liệu cục bộ khi đóng gói Vercel Serverless
├── .env                                 # Biến môi trường đang kích hoạt cục bộ (được loại trừ khỏi Git)
├── .env.example                         # Tệp cấu hình mẫu cho cả môi trường Local và Cloud (Neon/Vercel)
├── requirements.txt                     # Core dependencies gọn nhẹ (<250 MB) cho Vercel Serverless + Neon pgvector
├── requirements-local.txt               # Full dependencies cho Local & Docker (Core + ChromaDB + Sentence-Transformers + Pytest)
├── requirements-render.txt              # Lightweight dependencies cho Cloud Container 512 MB RAM (ChromaDB, không PyTorch)
├── pytest.ini                           # Cấu hình Pytest tự động
├── .gitignore                           # Cấu hình loại trừ tệp nhạy cảm, CSDL cục bộ và tệp tạm
└── AI_DEVELOPMENT_GUIDELINES.md         # Quy chuẩn phát triển phần mềm bắt buộc dành cho AI
```

---

## 🌟 Các Tính năng Nổi bật

### 1. Phân hệ Hỏi - Đáp Tri thức Nội bộ (RAG Engine)
- **Ingestion Pipeline chống nạp trùng lặp & Structural Chunking**: Tự động băm mã SHA-256, chuẩn hóa số trang 1-based, ghép trang liên tục cho văn bản Quy chế (`Chương` / `Điều` / `Khoản`) và chia tách theo ranh giới Khoản với `0 overlap`. Truyền đầy đủ metadata từ Khoản cha xuống chunk con (`chapter`, `article_number`, `article_title`, `parent_id`, `clause_id`, `clause_number`, `clause_part_index`, `is_clause_continuation`, `page_start`, `page_end`).
- **Multilingual Embedding (Tiếng Việt)**: Sử dụng `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` cho độ chính xác ngữ nghĩa vượt trội.
- **Structured Metadata Retrieval & Scope Filtering**: Tự động nhận diện truy vấn cấu trúc (`Chương`, `Điều`, `Khoản` — hỗ trợ ánh xạ hai chiều số Ả Rập ↔ số La Mã `1 ↔ I`, lọc chặt theo `clause_id` khi hỏi Khoản cụ thể, phân biệt Điều trùng số qua `parent_id`), kết hợp Dense Vector + BM25 Okapi và mở rộng chunk anh em theo `clause_id` / `parent_id`.
- **Trình bày Markdown Pháp quy & Chống mất phần dài**: Tự động chuẩn hóa bố cục Khoản (`1.`, `2.`, ...), thụt lề Điểm (`a)`, `b)`, `c)`), loại bỏ tag phân mảnh nội bộ và chống trùng lặp theo `chunk_id` để giữ trọn nội dung các Điều nhiều phần.
- **Quản lý Vector Chunks & Chọn Model AI trên Giao diện**: Hỗ trợ xem danh sách tệp/chunks, xóa chunks theo từng tệp hoặc từng chunk cụ thể, và chuyển đổi linh hoạt Model AI từ `.env` (`openai`, `gemini`, `mock`) hoặc **Ollama Local** ngay trên thanh sidebar.
- **Anti-Hallucination Guardrails**: Ép LLM chỉ trả lời dựa trên tài liệu cung cấp, giữ nguyên số Điều/Khoản/Điểm gốc; từ chối lịch sự nếu không có thông tin; đính kèm trích dẫn nguồn (**Source Citations** kèm `metadata` cấu trúc trong SSE).
- **Streaming SSE & Chạy ngầm Đa phiên**: Đẩy từng token chữ cái ra client mượt mà qua SSE; tách tác vụ sinh câu trả lời thành `asyncio.Task` độc lập (`ChatStreamManager`) nên khi người dùng chuyển sang lịch sử khác, đổi tab hoặc F5 thì AI vẫn tiếp tục trả lời đến khi hoàn tất và tự lưu vào SQLite (chỉ dừng khi bấm **Dừng** qua `POST /api/v1/chat/stop`).
- **Đăng ký / Đăng nhập, Cô lập Dữ liệu & Kiến trúc Lưu trữ Kép (Local ↔ Cloud)**: Xác thực JWT HS256 + băm mật khẩu PBKDF2-HMAC-SHA256 (stdlib). Khi chạy Local/Docker, hệ thống tự động lưu tài khoản, lịch sử hội thoại, phòng phỏng vấn trong **SQLite WAL** (`./data/*.db`) và mỗi tài khoản sở hữu **ChromaDB collection riêng** (`kb_user_<user_id>`). Khi cấu hình `DATABASE_URL` / `POSTGRES_URL`, lớp `UnifiedConnection` (`core/db.py`) và `PostgresVectorCollection` (`rag/pg_vector_store.py`) tự động chuyển toàn bộ sang **PostgreSQL + `pgvector` (Neon/Vercel)** mà không cần sửa đổi logic nghiệp vụ; đồng thời hỗ trợ tải tệp tài liệu lớn phân mảnh (`<= 3 MB/chunk`) qua **Vercel Blob** (`BLOB_READ_WRITE_TOKEN`). Giao diện bắt buộc đăng nhập nhưng vẫn giữ link mời phỏng vấn ứng viên (`/join/{room_id}`) công khai.

### 2. Phân hệ Phân tích Dữ liệu Doanh thu, Bảng lương & Biểu đồ Trực quan (Data Analytics Core)
- **Tải tệp trực tiếp trong khung chat**: Hỗ trợ tải tệp `.xlsx`, `.xls`, `.csv` gắn theo `session_id` (lưu tách biệt theo phiên trong `SessionDatasetStore`) và gợi ý sẵn các câu hỏi phân tích phù hợp với dữ liệu thực tế.
- **Đọc Excel thông minh & Đánh giá công thức không có cache**: Tự dò dòng tiêu đề chính xác, hỗ trợ **tiêu đề gộp 2 tầng** (như `PHỤ CẤP`, `CÁC KHOẢN TRỪ`), tự tính công thức Excel (`=SUM`, `=SUMIF`, `=ROUND`, tham chiếu liên sheet) qua `excel_formula_evaluator.py`, tách nhóm `Bộ phận` từ dòng tổng nhóm và loại bỏ dòng tổng/ghi chú cuối bảng để **tránh cộng trùng (double counting)**.
- **Chuẩn hóa số Việt Nam/Quốc tế & Bảo toàn đơn vị gốc**: Phân biệt dấu phân cách hàng nghìn (`.`) và dấu thập phân trong chuỗi số tiếng Việt/quốc tế; giữ nguyên đơn vị thực tế của tệp (chỉ hiển thị `VNĐ` khi dữ liệu hoặc tiêu đề cột có ngữ cảnh tiền tệ).
- **Intent Router phân tách Quy chế vs Phân tích Số liệu**: Khi đang gắn `dataset_id` trong phiên chat, `RAGCoordinator` tự động nhận diện câu hỏi về Quy chế/Điều khoản để đưa về `CleanRAGCore`, còn câu hỏi phân tích số liệu/biểu đồ được điều phối về `RevenueAnalyticsService`.
- **Tổng hợp KPI, Xếp hạng & Biểu đồ Recharts tương tác**: Hỗ trợ xếp hạng Top N toàn kỳ, gom nhóm Top + `"Khác"`, lọc điều kiện `= 0`, so sánh trực tiếp cặp đối tượng/nhân sự, đính chính rõ các cột không có trong tệp (`data_notes`), và render **KPI Cards + Biểu đồ Cột / Đường / Tròn đa chuỗi (`Recharts`) + Bảng chi tiết** ngay trong tin nhắn trả lời qua sự kiện SSE `analytics`.
- **Xuất Báo cáo chuẩn Excel (`.xlsx`)**: Hỗ trợ tải trực tiếp tệp báo cáo `.xlsx` ngay trên giao diện phân tích (hoặc qua `POST /api/v1/analytics/export/xlsx`), tiêu đề mặc định `"BÁO CÁO PHÂN TÍCH DỮ LIỆU NỘI BỘ"`, gồm tối đa 4 sheet: `Tong_Quan_KPI`, `Bang_Tong_Hop` (có công thức `=SUM(...)` hợp lý), `Du_Lieu_Bieu_Do` (nhúng biểu đồ Excel gốc Cột/Đường/Tròn) và `Du_Lieu_Goc_Lam_Sach` (nếu dataset còn trong phiên), có chống Excel Formula Injection và bảo toàn đơn vị gốc.

### 3. Phân hệ Sàng lọc CV Tuyển dụng (CV Screening Core)
- **Đọc đa định dạng**: Đọc sạch sẽ `.pdf`, `.docx`, `.txt`, `.md` qua `DocumentLoaderFactory`.
- **Trích xuất thông tin có cấu trúc**: Bóc tách họ tên, email, số điện thoại, địa điểm, liên kết GitHub/LinkedIn, kinh nghiệm làm việc, học vấn và danh mục kỹ năng.
- **Chấm điểm theo trọng số & Chống ảo giác (Anti-Hallucination Guard)**:
  - Bắt buộc phải có bằng chứng thực tế trích xuất trực tiếp từ CV.
  - Nếu kỹ năng hoặc kinh nghiệm không xuất hiện trong CV, hệ thống chấm điểm **0.0** và ghi rõ `evidence: "Không tìm thấy thông tin trong CV"`, **tuyệt đối không tự suy đoán**.
  - Tính điểm tổng thể theo bình quân gia quyền của từng tiêu chí và phân loại mức độ phù hợp (`STRONG_FIT`, `POTENTIAL_FIT`, `BORDERLINE`, `NOT_FIT`).
- **Sàng lọc theo lô (Batch Processing) & Xếp hạng Ứng viên**:
  - Hỗ trợ tải lên nhiều CV cùng lúc cho một vị trí tuyển dụng.
  - Tự động sắp xếp ứng viên theo điểm số từ cao xuống thấp, xác định ngay ứng viên tiềm năng nhất (`top_candidate`).
- **Báo cáo chuyên nghiệp cho HR & Gợi ý Câu hỏi Phỏng vấn**:
  - Tự động tổng hợp điểm mạnh nổi bật kèm trích dẫn và điểm còn thiếu/chưa rõ.
  - Soạn thảo bản tóm tắt nhận định và khuyến nghị tuyển dụng (**Executive Summary**).
  - Tự động sinh danh sách câu hỏi phỏng vấn **cá nhân hóa riêng cho từng hồ sơ CV** (không lặp khuôn mẫu): ưu tiên gọi LLM (Gemini/OpenAI/Ollama) bám sát dự án, công ty, số liệu thành tựu và khoảng trống kỹ năng thực tế của từng ứng viên; khi offline/mock tự chuyển sang bộ fallback ghép đúng tên công ty với từng thành tựu trong CV.

### 4. Phân hệ Phỏng vấn Trực tiếp cùng AI (Live AI Interview)
- **2 chế độ phòng họp**: `ai_interviewer` (AI tự hỏi – nghe – đánh giá) và `hr_copilot` (HR hỏi, AI chấm điểm & gợi ý câu hỏi riêng cho HR). Ứng viên vào phòng qua link công khai `/join/{room_id}?token=...` và **không bao giờ** thấy bảng điểm / báo cáo.
- **AI hiểu ngữ nghĩa câu trả lời (LLM)**: mỗi lượt ứng viên nói được phân loại `answered` / `partial` / `off_topic` / `repeat_or_clarify` / `inappropriate` để AI phản hồi tự nhiên: ghi nhận đúng ý rồi chuyển câu, hỏi đào sâu, kéo về đúng trọng tâm khi lạc đề, nhắc lại câu hỏi khi được yêu cầu, giữ tác phong chuyên nghiệp trước lời lẽ thiếu nghiêm túc. Chỉ tăng chỉ số câu hỏi khi thực sự chuyển câu (không kết thúc sớm). Tự fallback qua nhiều model Gemini khi gặp `404/429/503`, có heuristic dự phòng khi chạy `mock`.
- **Nộp câu trả lời thủ công**: không giới hạn thời gian im lặng — ứng viên suy nghĩ thoải mái và chỉ gửi khi bấm **"Nộp câu trả lời (Gửi AI)"** (hoặc gõ văn bản).
- **Giọng đọc tiếng Việt ổn định**: Edge TTS (`vi-VN-HoaiMyNeural`) retry 3 lần + giọng dự phòng → fallback **gTTS** trên server → cache LRU 64 câu; frontend hủy audio cũ tránh phát chồng tiếng, trễ 400ms chống vọng loa và loại bỏ giọng eSpeak rè trên Linux.
- **Chống gian lận nhiều lớp (chỉ áp dụng cho Ứng viên)**:
  - Tự động bật **toàn màn hình (F11)** khi vào phòng; thoát ra sẽ bị phủ màn hình yêu cầu bật lại và ghi log cho HR.
  - **Cảnh báo chuyển tab 2 lần**: lần 1 (vàng), lần 2 (đỏ – cảnh báo cuối), lần 3 tự động kết thúc phiên và gửi nhật ký vi phạm tới HR.
  - Phát hiện dán văn bản (paste), tắt camera, nhiều khuôn mặt / rời khung hình / nhìn lệch (MediaPipe FaceLandmarker), nghi đọc đáp án AI → tính **Chỉ số Trung thực** trong báo cáo.
- **Rời phòng đúng chuẩn**: nút "Rời phòng" của ứng viên ngắt camera/micro/WebSocket, gọi `POST /api/v1/interview/rooms/{room_id}/leave`, báo HR và (ở chế độ AI chủ trì) tự chốt báo cáo cho HR.

---

## 🚀 Hướng dẫn Cài đặt & Khởi chạy

### 1. Yêu cầu Hệ thống & Cài đặt Thư viện Backend

- **Backend**: Python 3.10+
- **Frontend**: Node.js 20+ và `npm`

```bash
# Khởi tạo môi trường ảo Python
python3 -m venv .venv
source .venv/bin/activate

# Cài đặt đầy đủ dependencies cho Local Dev (Core API + ChromaDB + Sentence-Transformers + Pytest)
pip install -r requirements-local.txt

# Lưu ý: Dự án phân tách 3 tệp requirements tối ưu cho từng hạ tầng:
# - requirements-local.txt  : Chạy Local / Docker đầy đủ (ChromaDB + HuggingFace MiniLM + Pytest)
# - requirements.txt        : Bản gọn nhẹ (<250 MB) cho Vercel Serverless + Neon PostgreSQL (pgvector)
# - requirements-render.txt : Bản nhẹ không PyTorch cho Cloud Container 512 MB RAM (Render Free/Starter)

# Thiết lập file môi trường (nếu chưa có)
cp .env.example .env
```

### 2. Khởi chạy FastAPI Backend Service

```bash
# Chạy trực tiếp qua script main.py (khuyến nghị, đã bật sẵn reload=True):
python3 main.py

# Hoặc chạy bằng uvicorn:
uvicorn server:app --host 0.0.0.0 --port 8000 --reload
```

- **Swagger UI Interactive Docs**: [http://localhost:8000/docs](http://localhost:8000/docs)
- **ReDoc Documentation**: [http://localhost:8000/redoc](http://localhost:8000/redoc)
- **Root Health Check**: [http://localhost:8000/](http://localhost:8000/)

### 3. Khởi chạy ReactJS Frontend (`frontend/`)

Mở một terminal mới:
```bash
cd frontend
npm install
npm run dev
```
Truy cập giao diện tương tác tại: [http://localhost:5173](http://localhost:5173) (Vite tự động proxy `/api` về `http://127.0.0.1:8000`).

> 💡 *Khi build bản production cho Frontend:*
> ```bash
> cd frontend
> npm run build
> ```
> *(Có thể cấu hình biến môi trường `VITE_API_URL` nếu triển khai Backend ở địa chỉ khác.)*
>
> 💡 *Sử dụng menu bên thanh điều hướng Sidebar để chuyển đổi linh hoạt giữa:*
> - **Chế độ 1**: `Hỏi - Đáp Nội bộ` (kèm các panel trượt quản lý **Cơ sở tri thức**, **Phiên & Lịch sử**, **Cài đặt Model & RAG** và Phân tích dữ liệu Excel/CSV)
> - **Chế độ 2**: `Sàng lọc CV (HR)` (hỗ trợ kéo-thả nhiều tệp CV, xóa từng tệp/tất cả, dán text, xếp hạng & mời phỏng vấn trực tiếp)
> - **Chế độ 3**: `Phỏng vấn AI (Live)` (phòng họp Google Meet / LiveKit cho AI chủ trì hoặc HR Copilot, chấm điểm live & xuất báo cáo)
> - **Link công khai cho Ứng viên**: `/join/{room_id}?token={candidate_token}` (cô lập hoàn toàn khỏi giao diện nội bộ)

### 4. Chạy Bằng Docker & Docker Compose (Khuyên dùng cho Triển khai Nhanh)

> 💡 Nếu đang chạy dev cục bộ (`python main.py` hoặc `npm run dev`), hãy tắt trước để tránh trùng cổng `8000` / `5173` (hoặc đổi cổng qua `BACKEND_PORT=18000 FRONTEND_PORT=3000`).

**Cách A — Mặc định (Dùng OpenAI/Gemini API trong `.env` hoặc Ollama đã cài trên máy host):**
```bash
cp .env.example .env   # Bỏ qua nếu đã có .env
docker compose up -d --build
```
- **Giao diện Web ReactJS**: [http://localhost:5173](http://localhost:5173)
- **Backend API & Swagger Docs**: [http://localhost:8000/docs](http://localhost:8000/docs)
- Dữ liệu Vector DB trong `./data` được mount trực tiếp vào container; cache model Embedding được giữ lâu dài trong volume `hf_cache`.

**Cách B — Bật kèm container Ollama đóng gói (cho máy chưa cài Ollama):**
```bash
DOCKER_OLLAMA_HOST=http://ollama:11434 \
DOCKER_OLLAMA_BASE_URL=http://ollama:11434/v1 \
docker compose --profile ollama up -d --build

# Tải model 1 lần duy nhất (được lưu vĩnh viễn trong volume ollama_data)
docker compose exec ollama ollama pull qwen2.5:latest
```

**Cách C — Tự host thêm LiveKit hoặc Deploy lên Internet có HTTPS tự động (Caddy):**
```bash
# Chạy kèm container LiveKit local (nếu không dùng LiveKit Cloud)
docker compose --profile livekit up -d --build

# Deploy lên VPS với domain thật (tự động cấp SSL HTTPS để trình duyệt mở Camera/Micro)
APP_DOMAIN=hr.company.com INTERVIEW_PUBLIC_BASE_URL=https://hr.company.com \
docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d --build
```

### 5. Triển khai Cloud (Vercel + Neon `pgvector` hoặc Render / Railway)

- **Triển khai Full-stack trên Vercel Services (`vercel.json`)**:
  - Tệp `vercel.json` đã cấu hình sẵn 2 service (`frontend` Vite SPA và `backend` FastAPI `server:app` với `maxDuration: 300s`).
  - Kết nối **Neon Postgres** (bật extension `pgvector`, cung cấp `DATABASE_URL` / `POSTGRES_URL`) và **Vercel Blob** (`BLOB_READ_WRITE_TOKEN`) để lưu trữ bền vững và hỗ trợ upload tài liệu lớn vượt ngưỡng 4.5 MB payload của Serverless.
  - Cấu hình `EMBEDDING_PROVIDER=gemini` (kèm `EMBEDDING_MODEL_NAME=gemini-embedding-001` và `GOOGLE_API_KEY`) hoặc `openai`.
- **Triển khai Container trên Render (`render.yaml`) / Railway (`railway.json`)**:
  - Dùng trực tiếp `Dockerfile.backend` (với host 512 MB RAM có thể truyền build-arg `INSTALL_TORCH=false REQUIREMENTS_FILE=requirements-render.txt` và đặt `EMBEDDING_PROVIDER=gemini`).

### 6. Chạy Toàn bộ Bộ Kiểm thử Tự động (104 Test Cases)

```bash
pytest -c pytest.ini tests_rag/ -v
```

---

## 📡 Tài liệu API Mẫu (cURL Examples)

### 1. Sàng lọc Hồ sơ CV Tuyển dụng Hàng loạt (`POST /api/v1/cv/screen`)
```bash
curl -X POST "http://localhost:8000/api/v1/cv/screen" \
  -F 'criteria={"job_title": "Senior Backend Developer", "required_skills": ["Python", "FastAPI"], "passing_score": 70.0}' \
  -F "files=@./docs_sample/CV_Nguyen_Van_A.pdf" \
  -F "files=@./docs_sample/CV_Tran_Thi_B.docx"
```

### 2. Sàng lọc CV từ Chuỗi Văn bản (`POST /api/v1/cv/screen-text`)
```bash
curl -X POST "http://localhost:8000/api/v1/cv/screen-text" \
  -H "Content-Type: application/json" \
  -d '{
    "cv_text": "NGUYỄN VĂN AN\nEmail: an.nguyen@example.com\nKỸ NĂNG: Python, FastAPI, Docker\nKINH NGHIỆM: 4 năm phát triển Backend...",
    "criteria": {
      "job_title": "Senior Python Developer",
      "required_skills": ["Python", "FastAPI"],
      "passing_score": 70.0
    },
    "file_name": "CV_Nguyen_Van_An.txt"
  }'
```

### 3. Lấy Danh sách Tiêu chí Tuyển dụng Mẫu (`GET /api/v1/cv/sample-criteria`)
```bash
curl http://localhost:8000/api/v1/cv/sample-criteria
```

### 4. Nạp Tài liệu vào Vector DB (`POST /api/v1/documents/upload`)
```bash
curl -X POST "http://localhost:8000/api/v1/documents/upload" \
  -F "file=@./docs_sample/Quy_che_noi_bo_quan_tri.pdf"
```

### 5. Hỏi - Đáp Streaming SSE (`POST /api/v1/chat/stream`)
```bash
curl -N -X POST "http://localhost:8000/api/v1/chat/stream" \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "user-session-01",
    "query": "Quy định làm việc từ xa WFH của công ty như thế nào?",
    "strategy": "hybrid",
    "k": 6,
    "threshold": 0.35
  }'
```

### 6. Xem Thống kê & Quản lý Chunks Vector Store (`GET /api/v1/documents/stats`, `GET/DELETE /api/v1/documents/chunks`)
```bash
# Xem thống kê tổng quan
curl http://localhost:8000/api/v1/documents/stats

# Liệt kê danh sách tệp và chunks đang lưu
curl http://localhost:8000/api/v1/documents/chunks

# Xóa toàn bộ chunks của một tệp cụ thể
curl -X DELETE "http://localhost:8000/api/v1/documents/chunks" \
  -H "Content-Type: application/json" \
  -d '{"file_name": "Du thao quy che noi bo quan tri.pdf"}'
```

### 7. Xem & Chuyển đổi Model AI (.env & Ollama) (`GET/POST /api/v1/llm/config`)
```bash
# Xem model đang dùng và danh sách model Ollama đã tải
curl http://localhost:8000/api/v1/llm/config

# Chuyển sang model Ollama local và lưu vào .env
curl -X POST "http://localhost:8000/api/v1/llm/config" \
  -H "Content-Type: application/json" \
  -d '{"llm_provider": "ollama", "llm_model_name": "qwen2.5:latest", "save_to_env": true}'
```

### 8. Phân tích Dữ liệu Doanh thu / Bảng lương & Biểu đồ (`POST /api/v1/analytics/upload`, `/analyze`, `/datasets/{session_id}`)
```bash
# 1. Tải tệp dữ liệu (.xlsx/.csv) vào phiên chat
curl -X POST "http://localhost:8000/api/v1/analytics/upload" \
  -F "session_id=user-session-01" \
  -F "file=@./docs_sample/doanh_thu_mau_2025.csv"

# 2. Xem hoặc gỡ dataset đang gắn trong phiên
curl http://localhost:8000/api/v1/analytics/datasets/user-session-01
# curl -X DELETE "http://localhost:8000/api/v1/analytics/datasets/user-session-01/<dataset_id>"

# 3. Phân tích đồng bộ ngoài luồng chat (hoặc truyền thêm "dataset_id" vào POST /api/v1/chat/stream)
curl -X POST "http://localhost:8000/api/v1/analytics/analyze" \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "user-session-01",
    "dataset_id": "<dataset_id>",
    "query": "Tổng kết doanh thu theo từng tháng và top sản phẩm cao nhất"
  }'

# 4. Xuất báo cáo phân tích số liệu ra tệp chuẩn .xlsx
curl -X POST "http://localhost:8000/api/v1/analytics/export/xlsx" \
  -H "Content-Type: application/json" \
  -o "bao_cao_phan_tich.xlsx" \
  -d '{
    "session_id": "user-session-01",
    "dataset_id": "<dataset_id>",
    "include_raw_data": true,
    "analytics": { ... }
  }'
```

### 9. Đăng ký, Đăng nhập & Dừng Streaming (`POST /api/v1/auth/*`, `POST /api/v1/chat/stop`)
```bash
# Đăng ký tài khoản mới (tự trả JWT access_token)
curl -X POST "http://localhost:8000/api/v1/auth/register" \
  -H "Content-Type: application/json" \
  -d '{"username": "nguyenvana", "password": "Password123", "full_name": "Nguyễn Văn A", "department": "Kế toán"}'

# Đăng nhập
curl -X POST "http://localhost:8000/api/v1/auth/login" \
  -H "Content-Type: application/json" \
  -d '{"username": "nguyenvana", "password": "Password123"}'

# Dừng chủ động tác vụ AI đang trả lời ngầm cho một phiên
curl -X POST "http://localhost:8000/api/v1/chat/stop" \
  -H "Authorization: Bearer <access_token>" \
  -H "Content-Type: application/json" \
  -d '{"session_id": "user-session-01"}'
```

### 10. Phỏng vấn AI: Tạo phòng, TTS & Ứng viên rời phòng (`/api/v1/interview/*`)
```bash
# Tạo phòng phỏng vấn AI chủ trì (trả về hr_token, candidate_token & candidate_join_path)
curl -X POST "http://localhost:8000/api/v1/interview/rooms" \
  -H "Content-Type: application/json" \
  -d '{"candidate_name": "Trần Minh Tuấn", "mode": "ai_interviewer", "criteria": {"job_title": "Backend Python", "required_skills": ["Python", "FastAPI"], "passing_score": 70}}'

# Tổng hợp giọng nói tiếng Việt (audio/mpeg; header X-TTS-Provider: edge | gtts | openai)
curl -X POST "http://localhost:8000/api/v1/interview/tts" \
  -H "Content-Type: application/json" -o cau_hoi.mp3 \
  -d '{"text": "Xin chào, bạn hãy giới thiệu ngắn gọn về bản thân."}'

# Ứng viên rời phòng (chế độ ai_interviewer sẽ tự chốt báo cáo cho HR, không trả báo cáo cho ứng viên)
curl -X POST "http://localhost:8000/api/v1/interview/rooms/<room_id>/leave?token=<candidate_token>"
```

---

## ⚙️ Bảng Biến Môi trường (.env)

Tất cả các tham số có thể điều chỉnh linh hoạt trong tệp `.env` (tham khảo mẫu tại [.env.example](./.env.example)):

| Biến Môi trường | Giá trị Mặc định | Ý nghĩa |
| :--- | :--- | :--- |
| `DATABASE_URL` / `POSTGRES_URL` | *(Trống — dùng SQLite & ChromaDB)* | Chuỗi kết nối PostgreSQL (Neon/Vercel); khi có giá trị sẽ tự chuyển toàn bộ CSDL & Vector Store sang Postgres + `pgvector` |
| `BLOB_READ_WRITE_TOKEN` | *(Trống)* | Token Vercel Blob phục vụ upload tài liệu lớn theo từng chunk (`<= 3 MB`) trên Vercel Serverless |
| `CHROMA_PERSIST_DIR` | `./data/chroma_db` | Thư mục lưu trữ dữ liệu ChromaDB cục bộ (khi không dùng `DATABASE_URL`) |
| `CHROMA_COLLECTION_NAME` | `internal_knowledge_base` | Tên collection vector mặc định |
| `EMBEDDING_PROVIDER` | `huggingface` | Nhà cung cấp embedding (`huggingface`, `gemini`, `openai`, hoặc `local`) |
| `EMBEDDING_MODEL_NAME` | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | Mô hình vector (VD: `gemini-embedding-001` khi dùng `gemini`) |
| `CHUNK_SIZE` | `1000` | Số ký tự tối đa của một đoạn văn bản |
| `CHUNK_OVERLAP` | `200` | Số ký tự gối đầu giữa 2 đoạn văn bản liền kề |
| `DEFAULT_RETRIEVER_STRATEGY` | `similarity` | Chiến lược mặc định (`similarity`, `hybrid`, `mmr`, `similarity_score_threshold`) |
| `DEFAULT_TOP_K` | `4` | Số lượng tài liệu trích xuất mặc định (trên UI là 6) |
| `DEFAULT_SCORE_THRESHOLD` | `0.5` | Ngưỡng điểm tương đồng tối thiểu |
| `MMR_LAMBDA_MULT` | `0.7` | Hệ số cân bằng giữa Relevance và Diversity của MMR |
| `LLM_PROVIDER` | `mock` | Nhà cung cấp LLM (`openai`, `gemini`, `ollama`, hoặc `mock`). Khuyên dùng `gemini` để AI Phỏng vấn hiểu ngữ nghĩa |
| `LLM_MODEL_NAME` | `gpt-4o-mini` | Tên mô hình ngôn ngữ lớn (VD: `gemini-2.5-flash`) |
| `LLM_TEMPERATURE` | `0.0` | Độ sáng tạo (0.0 chống ảo giác tối đa) |
| `OPENAI_API_KEY` | *(Khóa API)* | API key truy cập LLM |
| `OPENAI_BASE_URL` | `https://openrouter.ai/api/v1` | Endpoint API tương thích OpenAI |
| `GOOGLE_API_KEY` | *(Khóa API)* | API key Google Gemini |
| `OLLAMA_HOST` | `http://localhost:11434` | Địa chỉ server Ollama để quét model đã tải |
| `OLLAMA_BASE_URL` | `http://localhost:11434/v1` | Endpoint OpenAI-compatible của Ollama |
| `APP_USERS_DB_PATH` | `./data/app_users.db` | Đường dẫn SQLite lưu tài khoản người dùng và lịch sử chat bền vững |
| `AUTH_SECRET_KEY` | *(Tự sinh nếu để trống)* | Khóa bí mật ký JWT HS256 |
| `AUTH_TOKEN_EXPIRE_HOURS` | `168` | Thời hạn JWT Access Token (giờ, mặc định 7 ngày) |
| `AUTH_REQUIRED` | `False` | Bật `True` để bắt buộc Bearer token cho API chat/documents/analytics kể cả khi gọi trực tiếp |
| `INTERVIEW_DB_PATH` | `./data/interviews.db` | SQLite lưu phòng họp, transcript, sự kiện giám sát & báo cáo phỏng vấn |
| `HR_API_KEY` | *(Trống)* | Khóa bảo vệ API quản trị phòng của HR (header `X-HR-API-Key`) khi deploy Internet |
| `LIVEKIT_URL` / `LIVEKIT_API_KEY` / `LIVEKIT_API_SECRET` | *(Trống)* | Cấu hình LiveKit Cloud/Self-host để truyền video đa điểm (trống = chế độ WebSocket cục bộ) |
| `INTERVIEW_STT_PROVIDER` | `browser` | Nhận diện giọng nói (`browser` hoặc `deepgram`; server tự fallback Whisper/Gemini Audio) |
| `DEEPGRAM_API_KEY` | *(Trống)* | API key Deepgram Nova-2 (tùy chọn) |
| `INTERVIEW_TTS_PROVIDER` | `edge` | Giọng đọc AI: `edge` (retry + fallback gTTS), `openai`, hoặc `browser` |
| `INTERVIEW_TTS_VOICE` | `vi-VN-HoaiMyNeural` | Giọng Edge TTS chính (dự phòng tự động: `vi-VN-NamMinhNeural`) |
| `INTERVIEW_PUBLIC_BASE_URL` | *(Trống)* | Domain công khai dùng sinh link mời ứng viên (VD: `https://hr.company.com`) |
