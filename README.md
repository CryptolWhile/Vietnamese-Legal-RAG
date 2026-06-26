# Vietnamese Legal RAG

An advanced Agentic Retrieval-Augmented Generation (RAG) system for answering complex questions about Vietnamese legal documents, built with LangChain, FastAPI, and Gradio.

```
User question
     │
     ▼
┌────────────────────────────────────────────┐
│               Legal RAG Agent              │
│       (LangChain Tool-Calling Agent)       │
└──────────┬──────────────────┬──────────────┘
           │                  │
           ▼                  ▼
  ┌─────────────────┐  ┌───────────────────────────────┐
  │ Ingestion Engine│  │       Retrieval Strategies    │
  │                 │  │                               │
  │  HF download    │  │  1. Classify query intent     │
  │  HTML clean     │  │  2. Route to best retrieval   │
  │  Chunk text     │  │  3. Generate cited answer     │
  │  Chroma index   │  │                               │
  │  BM25 index     │  │  dense · bm25 · hybrid        │
  │  Graph index    │  │  reranker · graph             │
  └─────────────────┘  └───────────────────────────────┘
```

Instead of always using the same retrieval pipeline, the agent classifies each query and picks the right strategy to maximize accuracy:

| Query type | Signal keywords | Retrieval Strategy |
|------------|----------------|-----------|
| `multi_hop` | "sửa đổi", "thay thế", "căn cứ" | Graph traversal (amendment & reference chains) |
| `temporal` | "còn hiệu lực", "sau năm", "từ ngày" | Hybrid + date metadata filter |
| `factual` / `reasoning` | general questions | Hybrid → CrossEncoder rerank |

## Screenshots

### System Interface (Gradio)
![Web Interface](figures/UI:UX.png)

### Vector Database Management (ChromaDB)
![ChromaDB Admin](figures/ChromaDB.png)

## Technology Stack

| Component | Technology |
|-----------|-----------|
| Orchestration | LangChain (Tool Calling Agent) |
| LLM Providers | Gemini · OpenRouter · OpenAI · vLLM |
| Embeddings | Sentence-Transformers (`bkai-foundation-models/vietnamese-bi-encoder`) |
| Vector store | ChromaDB (HTTP server via Docker) |
| Sparse retrieval | `rank-bm25` (BM25Okapi) |
| Reranker | `BAAI/bge-reranker-v2-m3` CrossEncoder |
| Graph | NetworkX DiGraph (amended_by · references · replaces) |
| Backend API | FastAPI |
| Frontend UI | Gradio |

---

## Prerequisites

- Python ≥ 3.10
- Docker + Docker Compose (for ChromaDB)
- HuggingFace token (`HF_TOKEN`) — the legal dataset is gated
- One LLM API key (Google Gemini, OpenAI, or OpenRouter)

---

## Quick Start

### 1. Install Dependencies

```bash
git clone https://github.com/your-username/vietnamese-legal-rag.git
cd vietnamese-legal-rag
pip install -r requirements.txt
```

### 2. Configure Environment

Copy the example environment file and fill in your keys:

```bash
cp .env.example .env
```

Set up your `.env` file (Minimum required):

```bash
CHROMA_HOST=localhost
CHROMA_PORT=8000

# Set your preferred LLM provider (gemini, openai, openrouter)
LLM_PROVIDER=gemini
LLM_MODEL=gemini-1.5-flash
GOOGLE_API_KEY=AIzaSy...

HF_TOKEN=hf_...
```

### 3. Start ChromaDB Vector Store

```bash
docker-compose up -d
```

| Service | URL |
|---------|-----|
| ChromaDB | `http://localhost:8000` |
| Admin UI | `http://localhost:3001` |

### 4. Start Local Embedding Server (Optional)

If you are not using an external vLLM server, you can spin up the lightweight local embedding API:

```bash
python local_embedding_server.py
```

### 5. Ingest Documents

Run the ingestion pipeline to download data, chunk text, and build Vector, BM25, and Graph indexes:

```bash
# Run a quick smoke test on 100 documents
python src/scripts/ingest.py --sample 100

# Or ingest the full dataset
python src/scripts/ingest.py
```

### 6. Start the API and UI

Start the FastAPI backend:
```bash
python -m uvicorn src.api.app:app --host 0.0.0.0 --port 8001
# Docs available at http://localhost:8001/docs
```

Start the Gradio Frontend in a new terminal:
```bash
python ui/app.py
# UI available at http://localhost:7860
```

### 7. Ask a Question via API

You can query the API directly via cURL:

```bash
curl -X POST http://localhost:8001/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Luật Đất đai 2024 có hiệu lực từ ngày nào?",
    "strategy": "hybrid",
    "k": 5
  }'
```

```json
{
  "answer": "Theo Khoản 1 Điều 252 Luật Đất đai 2024, Luật này có hiệu lực thi hành từ ngày 01 tháng 01 năm 2025...",
  "sources": [
    {
      "doc_id": "31/2024/QH15",
      "title": "Luật Đất đai 2024"
    }
  ]
}
```

---

## Benchmarking

We provide a built-in benchmarking system to evaluate different retrieval strategies:

```bash
python src/scripts/run_benchmark.py --strategy all --sample 8
```

```text
=============================================================
Strategy          recall@5       ndcg@10  avg_latency_ms
=============================================================
naive               0.3125        0.2841           87.43
hybrid              0.4375        0.3912          142.17
reranker            0.5000        0.4530          389.62
graph               0.4375        0.4021          201.38
agentic             0.5625        0.5104          412.90
=============================================================
```

---

## Dataset Information

The system utilizes the [`th1nhng0/vietnamese-legal-documents`](https://huggingface.co/datasets/th1nhng0/vietnamese-legal-documents) dataset.

| Config | Size | Contents |
|--------|------|---------|
| `metadata` | ~153k | Title, type, authority, dates, sector, status |
| `content` | ~153k | Full text body |
| `relationships` | ~897k | Cross-document edges (amended_by, references, replaces) |
