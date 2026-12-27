# Miami Condo / HOA & Property Management Ops Copilot (100% Local Bilingual RAG)

A lightweight, **100% local, open-weight bilingual (English / Español) Retrieval-Augmented Generation (RAG)** system built for **Miami Condo/HOA & Property Management operations** — designed to run on standard **16 GB CPU-only office PCs** (or a single ~$550 shared office mini-PC) with **$0 marginal token cost**, **zero tenant PII leaving the office**, and **US-origin permissive open weights (MIT + Apache 2.0)**.

---

## Why This Stack? (Hardware, Economics & Policy Fit)

Most Miami property management offices run 8–16 GB RAM Dell/Lenovo business PCs without discrete GPUs, manage sensitive resident PII/leases, and face rising per-seat cloud AI costs and regulatory scrutiny around foreign-origin AI weights.

| Layer | Choice | Developer / Origin | License | Measured RAM (Ollama CPU) |
| :--- | :--- | :--- | :--- | :--- |
| **Generative LLM** | `phi4-mini` (3.8B Q4_K_M) | Microsoft (United States) | **MIT** | **3.1 GB** |
| **Multilingual Embedder** | `snowflake-arctic-embed2` (568M) | Snowflake (United States) | **Apache 2.0** | **1.2 GB** |
| **Combined Footprint** | **100% CPU-only via Ollama** | **US-Origin, Air-Gapped** | **MIT + Apache 2.0** | **4.3 GB total** |

*Model tags are configurable via `.env` — supporting an ultra-light 8 GB legacy PC profile (`llama3.2:3b` + `granite-embedding:278m`), a high-fluency profile (`gemma3:4b`), or open-weight comparisons (`qwen3:4b` + `bge-m3`).*

---

## System Architecture

```mermaid
flowchart LR
    PDF["Miami Condo / HOA & Lease PDFs<br/>(Rules, Fee Tables, Lease, Hurricane SOP)"] --> Parse["PyMuPDF Page & Table Parser<br/>(Tables -> Markdown)"]
    Parse --> Chunk["Clause/Page-Aware Chunker<br/>(doc, page, §clause_id, prose/table)"]
    Chunk --> Vec["SQLite + NumPy Vector Store<br/>(snowflake-arctic-embed2)"]
    Chunk --> BM25["Bilingual Accent-Insensitive<br/>BM25Plus Index"]

    Q["Resident / Staff Query<br/>(EN or ES)"] --> Ret["Hybrid Retriever<br/>(Weighted RRF Fusion)"]
    Vec --> Ret
    BM25 --> Ret

    Ret --> Gate["Layer-1 Guardrail:<br/>Calibrated Confidence Gate"]
    Gate -- "Low Similarity" --> Abstain["Bilingual Abstention +<br/>LCAM Escalation"]
    Gate -- "Supported" --> LLM["Local Ollama LLM (phi4-mini)<br/>Q&A or Email/Ticket Auto-Drafter"]
    LLM --> Verify["Layer-3 Guardrail:<br/>[S#] Verification & Expansion"]
    Verify --> UI["Streamlit Demo UI<br/>(Side-by-Side Citations + ROI Calc)"]
```

---

## Key Features

1. **Realistic Miami Condo/HOA & Lease Corpus (`scripts/generate_sample_pdfs.py`):**
   - Generates 4 realistic multi-page PDFs with structured **fee, deposit, fine, maintenance, and amenity tables** plus tricky **cross-clause exceptions**:
     - FHA/Florida Statute §760.27 Service Animal & ESA waivers (`§2.2`)
     - Intra-building unit transfer `$350` move-in fee exemption (`§4.2`)
     - Lease rent 5-day grace period (`§L.1`) vs. HOA assessment 10-day grace period (`§F.1`, `§F.4`)
     - SCRA / FL Stat. §83.682 active-duty military `$0` early lease termination (`§L.4`)
     - Miami-Dade hurricane shutter 72-hour removal + 14-day absentee exception (`§O.3`)
2. **Clause/Page-Aware Ingestion & Hybrid Retrieval (`src/ingestion/`, `src/retrieval/`):**
   - Preserves `§` clause IDs across page breaks and converts PDF tables to structured Markdown with repeated headers.
   - Zero-C++-friction local **SQLite + NumPy** cosine vector store fused with **BM25Plus** via Reciprocal Rank Fusion (RRF).
3. **Guardrailed Bilingual Copilot & Email/Ticket Auto-Drafter (`src/generation/`):**
   - Auto-detects English or Spanish and translates English policy clauses into Spanish with verified `[Document, p. X, §Clause]` citations.
   - Deterministic `[S#]` citation verification flags/strips fabricated tags.
   - Strict abstention & LCAM escalation for unanswerable, private-ledger, unratified special assessment, or legal-advice inquiries.
   - **Auto-Drafter Mode:** Converts a raw resident message into a ready-to-send EN/ES/bilingual email reply, internal operations ticket, and human-review checklist.
4. **Client-Ready Streamlit UI (`app/streamlit_app.py`):**
   - 5 tabs: **Bilingual Ops Copilot**, **Email & Ticket Auto-Drafter**, **Document Library & Live Client PDF Upload**, **Data Science Eval Benchmark**, and **Miami HOA ROI & 3-Year Cloud Price-Hike Calculator**.

---

## Data Science Evaluation Benchmark

Evaluated on a curated 36-question bilingual golden dataset (`data/eval/golden_qa.jsonl`: 12 English answerable, 14 Spanish cross-lingual answerable, and 10 EN/ES unanswerable governance traps) on an **AMD Ryzen 7 5825U (8C/16T CPU-only, 13.8 GiB usable RAM)**.

### 1. Retrieval Ablation (26 Answerable Bilingual Queries)

| Retrieval Mode | Recall@5 (All) | Recall@5 (EN) | Recall@5 (ES Cross-Lingual) | MRR@5 | p50 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| BM25-only (`BM25Plus`) | 88.5% | 100.0% | 78.6% | 0.7917 | 0.5 ms |
| Dense-only (`snowflake-arctic-embed2`) | 96.2% | 100.0% | 92.9% | 0.8814 | 874.9 ms |
| **Hybrid RRF (Dense + BM25)** | **96.2%** | **100.0%** | **92.9%** | **0.9327** | **869.0 ms** |

### 2. End-to-End Bilingual RAG Iteration (Error-Analysis Driven v1 → v2)

| Metric | v1 Baseline (`phi4-mini`) | v2 Prompt & Context Fix (`phi4-mini`) | Delta |
| :--- | :---: | :---: | :---: |
| **Recall@5 (All / EN / ES)** | 96.2% / 100.0% / 92.9% | **96.2% / 100.0% / 92.9%** | Held |
| **MRR@5** | 0.9327 | **0.9327** | Held |
| **Citation Accuracy (Valid Format)** | 94.1% (94.1%) | **95.0% (95.0%)** | +0.9 pts |
| **Fact Anchor Hit Rate** | 82.3% | **83.3%** | +1.0 pt |
| **True Abstention Rate (Unanswerables)** | 100.0% (10/10) | **100.0% (10/10)** | Held (0 hallucinations) |
| **False Abstention Rate (Answerables)** | 34.6% | **23.1%** | **-11.5 pts (-33% rel.)** |
| **Total Latency (p50 / p95)** | 31.0s / 46.4s | **22.4s / 33.7s** | **-28% faster** |
| **Avg CPU Throughput** | 6.38 tok/s | **8.79 tok/s** | **+38% faster** |
| **Est. Local Cost / 1,000 Queries** | $0.0487 *(existing PC)* | **$0.0364** *(existing PC)* / $5.13 *($550 mini-PC)* | **99.6% vs. $9.90 frontier API** |

*Iterative Error Analysis Note:* Inspecting v1 failures revealed that a 3.8B model over-abstains on cross-lingual EN→ES queries and numeric thresholds (`86°F > 82°F`, `60-lb ESA > 45-lb limit`) when top-5 context includes negative escalation prose (`§O.4`). Refining cross-lingual threshold instructions and tightening LLM context to top-4 chunks cut false abstentions by a third and cut p50 latency by 28% while keeping 100% unanswerable protection. To benchmark additional models against this baseline, run `python scripts/run_eval.py --llm gemma3:4b` or `--llm qwen3:4b`.

---

## Quickstart

### Prerequisites
- Python 3.11+ (tested on Python 3.13 on Windows)
- [Ollama](https://ollama.com) installed locally

```powershell
# 1. Pull Option A US-origin MIT + Apache 2.0 models
ollama pull snowflake-arctic-embed2
ollama pull phi4-mini

# 2. Create virtual environment and install lean dependencies
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt

# 3. Copy environment config
Copy-Item .env.example .env

# 4. Generate sample Miami Condo/HOA & Lease PDFs and build the hybrid index
.\.venv\Scripts\python.exe scripts\generate_sample_pdfs.py
.\.venv\Scripts\python.exe scripts\build_index.py

# 5. Run unit tests
.\.venv\Scripts\pytest.exe -v

# 6. Run the 36-question Data Science evaluation benchmark
.\.venv\Scripts\python.exe scripts\run_eval.py

# 7. Launch the client-ready Streamlit demo UI
.\.venv\Scripts\streamlit.exe run app\streamlit_app.py
```

---

## Project Structure

```text
├── app/streamlit_app.py            # 5-tab client-ready local demo UI + ROI & Price-Hike Calc
├── data/
│   ├── raw_pdfs/                   # Generated or client-uploaded Condo/HOA & Lease PDFs
│   ├── index/                      # Local SQLite metadata + NumPy normalized vectors + manifest
│   └── eval/                       # 36-question bilingual golden_qa.jsonl + saved benchmark reports
├── scripts/
│   ├── generate_sample_pdfs.py     # Builds 4 realistic Miami Condo/HOA PDFs w/ tables & exceptions
│   ├── build_index.py              # Clause/page ingestion + local Ollama embedding index builder
│   └── run_eval.py                 # Full DS evaluation benchmark + Dense/BM25/Hybrid ablation CLI
├── src/
│   ├── config.py                   # Typed settings & model compliance/hardware catalog
│   ├── ollama_client.py            # Thin HTTP client for local Ollama /api/embed & /api/chat
│   ├── ingestion/                  # PyMuPDF table/page parser + clause-aware chunker
│   ├── retrieval/                  # SQLite+NumPy vector store, bilingual BM25Plus, RRF fusion
│   ├── generation/                 # Bilingual EN/ES prompts, guardrails, citation verifier, copilot
│   └── evaluation/                 # Recall@5, MRR, citation/abstention/latency/cost metrics & runner
└── tests/test_pipeline.py          # Unit tests covering parser, BM25, vector store, guardrails, metrics
```
