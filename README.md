#  Local AI Code-Fix Microservice  
### *Secure Code Remediation using Local Qwen2.5-Coder + RAG + FastAPI*

This project implements a **local AI microservice** that analyzes insecure code, retrieves relevant security guidelines using **RAG**, rewrites the code securely, and returns:

-  **Fixed (secure) code**  
-  **Unified diff** between original and fixed  
-  **Explanation**  
-  **Token usage**  
-  **Latency metrics**  
-  **Retrieved remediation recipe**

Everything runs **locally** using an **open-source Qwen2.5 Coder 1.5B** model (HF Transformers), **SentenceTransformers** for RAG, and **FastAPI**.

---

#  Project Structure

```
project_root/
│
├── app/
│   ├── main.py                 # FastAPI app + /local_fix implementation
│   ├── config.py               # Settings (paths, defaults, model dir)
│   ├── schemas.py              # Pydantic request/response models
│   ├── models/
│   │   ├── llm_service.py      # Loads Qwen model + generation logic
│   ├── rag/
│   │   ├── retriever.py        # SentenceTransformer RAG retriever
│   ├── utils/
│       ├── diff_utils.py       # Unified diff generator
│       ├── metrics_logger.py   # CSV metrics logger
│
├── recipes/                    # Security remediation guidelines (RAG docs)
│    ├── sql_injection.txt
│    ├── hardcoded_secret.txt
│    ├── xss_dom_based.txt
│    ├── ssrf_basic.txt
│    ├── jwt_validation_issue.txt
│
├── qwen1.5b/                   # Local downloaded model directory
│
├── tests/
│    ├── test_model_loading.py  # Validates model generation
│    ├── test_api.py            # Validates API response schema
│    ├── test_rag.py            # Validates RAG retrieval
│
├── test_local.py               # Script sending multiple vulnerabilities
├── requirements.txt
├── Dockerfile
└── README.md
```

---

#  Features

###  Local LLM inference (no external calls)
Using **Qwen2.5-Coder-1.5B** loaded from local directory (`qwen1.5b/`).

###  `/local_fix` FastAPI endpoint  
Input:

```json
{
  "language": "java",
  "cwe": "CWE-89",
  "code": "..."
}
```

Output:

```json
{
  "fixed_code": "...",
  "diff": "...",
  "explanation": "...",
  "model_used": "qwen1.5b",
  "token_usage": {
    "input_tokens": 0,
    "output_tokens": 0
  },
  "latency_ms": 0
}
```

###  RAG Component (SentenceTransformers)
- Embeds recipe files under `recipes/`
- Retrieves **top-1** guideline  
- Injects into the LLM prompt

###  Diff Generation
Unified diff via `difflib.unified_diff`.

###  Metrics Logging
- Console logging  
- CSV file: `logs/metrics.csv`

###  Test Script
`test_local.py` sends 3 vulnerabilities.

###  Unit Tests
- Model loading  
- API validation  
- RAG retrieval  

###  Docker Support
Fully containerized service.

---

#  Installation

## 1. Install Dependencies

```bash
pip install -r requirements.txt
```

## 2. Make sure your local model exists

Your local model directory must look like:

```
qwen1.5b/
  config.json
  tokenizer.json
  merges.txt / vocab.json
  model.safetensors
```

---

#  Running the Service

Start FastAPI:

```bash
uvicorn app.main:app --reload
```

Open the API docs:

 http://127.0.0.1:8000/docs

---

#  Testing the Service

## 1. Manual Test

```bash
curl -X POST http://127.0.0.1:8000/local_fix   -H "Content-Type: application/json"   -d '{"language":"java","cwe":"CWE-89","code":"String q = "SELECT * FROM...""}'
```

## 2. Automated Test Script

```bash
python test_local.py
```

## 3. Unit Tests

```bash
pytest -q
```

---

#  Docker Usage

## Build the image

```bash
docker build -t local-code-fix-service .
```

## Run the container

```bash
docker run -p 8000:8000 local-code-fix-service
```

Then open:

 http://127.0.0.1:8000/docs

---

#  Metrics Output

Each request appends a row to:

```
logs/metrics.csv
```

Example row:

```
language,cwe,model_used,input_tokens,output_tokens,latency_ms,recipe_name
java,CWE-89,qwen1.5b,123,256,850.23,sql_injection
```

---

#  Extending the System

You can add:

- More recipe files  
- Additional CWE categories  
- New models (e.g., Qwen2.5-Coder-3B)  
- Advanced diff renderers  
- More RAG sources (PDFs, Markdown, docs)

---
