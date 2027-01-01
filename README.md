# memory-mcp-server

MCP server (giao thức `stdio`) cung cấp bộ nhớ dài hạn cho AI agent trên nền **PostgreSQL + pgvector**, hỗ trợ tìm kiếm hybrid (vector cosine + PostgreSQL full-text RRF), trích xuất fact nguyên tử (`FactExtractor`), xử lý xung đột (`ADD` / `UPDATE` / `DELETE` / `NOOP`) và lưu lịch sử audit (`memory_events`).

---

## 1. Cần cài đặt ứng dụng gì?

1. **Python 3.11+**
2. **Docker Desktop** (có Docker Compose) — hoặc PostgreSQL 16/17 đã cài sẵn extension `vector` (`pgvector`)
3. **Ollama** (để chạy LLM và Embedding local) — hoặc dùng API tương thích OpenAI
4. **MCP Client** (ví dụ: **VS Code + GitHub Copilot**)

---

## 2. Cấu trúc file quan trọng

| Đường dẫn | Vai trò |
| --- | --- |
| [.env.example](.env.example) / [.env](.env) | Biến môi trường mặc định khi chạy server/test trực tiếp từ terminal |
| [.vscode/mcp.json](.vscode/mcp.json) | Cấu hình MCP server cho VS Code Copilot (**lưu ý:** `env` trong file này sẽ **ghi đè** `.env` khi VS Code khởi chạy server) |
| [docker-compose.yml](docker-compose.yml) | Khởi chạy PostgreSQL 17 + `pgvector` ở cổng `5433` |
| [src/memory_mcp/server.py](src/memory_mcp/server.py) | Entry point MCP server (`store_memory`, `search_memories`, `list_memory_events`) |
| [src/memory_mcp/storage/schema.sql](src/memory_mcp/storage/schema.sql) | Schema bảng `memories` (vector 768 chiều) và `memory_events` |
| [src/memory_mcp/core/extractor.py](src/memory_mcp/core/extractor.py) | Trích xuất fact từ văn bản đầu vào |
| [src/memory_mcp/core/resolver.py](src/memory_mcp/core/resolver.py) | Quyết định `ADD` / `UPDATE` / `DELETE` / `NOOP` so với memory cũ |
| [src/memory_mcp/core/retriever.py](src/memory_mcp/core/retriever.py) | Tìm kiếm hybrid (dense + full-text RRF) |
| [tests/](tests/) | Bộ unit test và e2e test (chạy không cần DB/Ollama thật) |
| [eval/run_eval.py](eval/run_eval.py) | Script đánh giá resolver trên [eval/dataset.jsonl](eval/dataset.jsonl) |

---

## 3. Hướng dẫn cài đặt & chạy từng bước

### Bước 1: Khởi động PostgreSQL (`pgvector`)

```powershell
Copy-Item .env.example .env
docker compose up -d postgres
```

> Compose sẽ tự chạy [src/memory_mcp/storage/schema.sql](src/memory_mcp/storage/schema.sql) ở lần khởi tạo volume đầu tiên và mở cổng `5433` (`postgresql://memory:memory@localhost:5433/memory`).

### Bước 2: Tải model Ollama

Cần 1 model LLM (nên dùng model đa ngôn ngữ như `gemma3:4b` hoặc `qwen2.5:7b` nếu dùng tiếng Việt; tránh dùng model chỉ chuyên code như `qwen2.5-coder:7b`) và 1 model embedding 768 chiều:

```powershell
ollama pull gemma3:4b
ollama pull nomic-embed-text
```

Đảm bảo ứng dụng **Ollama** đang chạy nền (mặc định tại `http://localhost:11434`).

### Bước 3: Cài đặt Python environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

### Bước 4: Kiểm tra cấu hình

Kiểm tra `LLM_MODEL`, `EMBEDDING_MODEL`, `DB_URL` trong **cả 2 file**:
- [.env](.env) (dùng khi chạy bằng lệnh terminal)
- [.vscode/mcp.json](.vscode/mcp.json) (dùng khi chạy qua VS Code Copilot — `command` trỏ tới `python.exe` đã cài package, và `env` ghi đè `.env`)

> Nếu muốn dùng OpenAI-compatible API thay cho Ollama, đặt `LLM_PROVIDER=openai` (và/hoặc `EMBEDDING_PROVIDER=openai`), kèm `OPENAI_BASE_URL`, `OPENAI_API_KEY`, và tên model tương ứng. Lưu ý schema hiện tại yêu cầu `EMBEDDING_DIMENSIONS=768`.

### Bước 5: Chạy server

- **Cách 1 — Dùng với VS Code Copilot (khuyên dùng):**
  1. Mở project trong VS Code.
  2. Mở file [.vscode/mcp.json](.vscode/mcp.json) và bấm **Start** (hoặc **Restart** mỗi khi sửa cấu hình/code) trên server `memory`.
- **Cách 2 — Chạy trực tiếp qua terminal (`stdio`):**
  ```powershell
  memory-mcp-server
  ```
  Hoặc từ source checkout:
  ```powershell
  $env:PYTHONPATH="src"
  python -m memory_mcp.server
  ```

---

## 4. Cách sử dụng các MCP tools

Server cung cấp 3 tool:

1. **`store_memory(text)`**: tách fact từ `text`, đối chiếu tối đa 5 memory đang active, rồi thực hiện `ADD` / `UPDATE` / `DELETE` / `NOOP` và ghi audit log.
   - Ví dụ nhắc Copilot: `"Hãy dùng store_memory để lưu: Tôi yêu Cá Om Dưa"`
2. **`search_memories(query, limit=10)`**: tìm các memory đang active bằng RRF kết hợp vector cosine và PostgreSQL full-text search.
3. **`list_memory_events(limit=50)`**: xem lịch sử các sự kiện (`ADD`, `UPDATE`, `DELETE`, `NOOP`) kèm `details.reason`.

> Dữ liệu cũ khi `UPDATE` hoặc `DELETE` không bị xóa cứng mà được đánh dấu `is_active = FALSE`; bản ghi mới sẽ trỏ `supersedes_id` về bản ghi cũ.

---

## 5. Xử lý sự cố thường gặp

- **`psycopg_pool.PoolTimeout: pool initialization incomplete after 30.0 sec`**: PostgreSQL chưa chạy hoặc sai `DB_URL`. Hãy kiểm tra Docker Desktop và chạy `docker compose up -d postgres`.
- **`store_memory` trả về `{"stored": []}`**:
  - Gọi `list_memory_events` để xem lý do (`NOOP` nếu `MemoryResolver` từ chối, hoặc không có event nếu `FactExtractor` không tách được fact).
  - Nếu dùng tiếng Việt, kiểm tra lại `LLM_MODEL` trong **cả [.vscode/mcp.json](.vscode/mcp.json) và [.env](.env)** xem đã dùng model đa ngôn ngữ (như `gemma3:4b`, `qwen2.5:7b`) chưa, sau đó **Restart** lại MCP server trong VS Code.

---

## 6. Chạy test và đánh giá

```powershell
python -m pytest
python eval/run_eval.py
```

- `pytest` sử dụng mock nên không cần PostgreSQL hay Ollama đang chạy.
- `eval/run_eval.py` gọi trực tiếp LLM đang cấu hình để so sánh với baseline trên [eval/dataset.jsonl](eval/dataset.jsonl).
