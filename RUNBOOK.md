# Runbook — Personal Budget Assistant (Hybrid / LLM Startup Guide)

> **Important:** The application defaults to **`NLU_MODE=hybrid`** and **requires Hybrid or LLM mode** to run (`app/ui.py`, `app/cli.py`, `app/api.py`). Startup is blocked if `NLU_MODE=rule` is set or if the configured LLM backend (`ollama` or CUDA `transformers`) is unreachable or missing its model.

---

## 1. Local Laptop Pre-Flight Runbook (Windows PowerShell + Ollama `qwen2.5:3b`)

Execute these steps **in order** before launching the UI, CLI, or REST API.

### Step 1: One-Time Environment & Model Setup
```powershell
cd "D:\BITS\SEM-3 CONVERSATION AI\Personal-spend-analyser\Conv-AI-Personal-budget-analyser"

# 1) Create / activate virtual environment (skip if using global Python 3.10+)
python -m venv .venv
.venv\Scripts\Activate.ps1

# 2) Install Python dependencies
pip install -r requirements.txt

# 3) Create local .env from .env.example (already defaults to hybrid + qwen2.5:3b)
Copy-Item .env.example .env

# 4) Pull the 4GB-VRAM-friendly Qwen model once (~1.9 GB)
ollama pull qwen2.5:3b
```

Verify `.env` contains at minimum:
```dotenv
NLU_MODE=hybrid
LLM_BACKEND=auto
OLLAMA_URL=http://127.0.0.1:11434
OLLAMA_MODEL=qwen2.5:3b
OLLAMA_TIMEOUT=120.0
```
*(Set `LLM_BACKEND=ollama` explicitly if you want to force Ollama even when CUDA/Transformers packages exist.)*

---

### Step 2: Start Ollama First (Terminal 1 — Keep Running)
```powershell
ollama serve
```

Verify Ollama is listening and `qwen2.5:3b` is available (in Terminal 2):
```powershell
ollama list
Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags"
```
Expected: `qwen2.5:3b` appears in `ollama list` and `127.0.0.1:11434/api/tags` returns HTTP 200.

---

### Step 3: Start the Application (Terminal 2)
Pick any interface (all three enforce `ensure_llm_ready()` at startup):

- **Streamlit Web UI (recommended for interactive demos):**
  ```powershell
  cd "D:\BITS\SEM-3 CONVERSATION AI\Personal-spend-analyser\Conv-AI-Personal-budget-analyser"
  streamlit run app/ui.py
  ```
  Open `http://localhost:8501` and confirm the sidebar displays:
  `Session: ui-default | NLU: hybrid (ollama:qwen2.5:3b)`

- **Terminal CLI:**
  ```powershell
  python -m app.cli
  ```

- **Callable REST API (`http://127.0.0.1:8000`):**
  ```powershell
  python -m app.api
  # or with uvicorn:
  uvicorn app.api:app --host 127.0.0.1 --port 8000
  ```

---

### Step 4: Quick Smoke Check (Verify Live LLM Turn)
In the UI or CLI, send:
```text
Salary is 100000, rent 10% of my salary
```
Check the Streamlit sidebar line beneath `NLU: hybrid (ollama:qwen2.5:3b)` — it should report `Last turn: llm | intent add_expense` (cold first turn ~60–70s on CPU, warm turns ~12–15s).

---

## 2. BITS Prayogshala GPU Runbook (`Qwen/Qwen2.5-7B-Instruct`)

On Linux GPU nodes (`bash`), configure `.env` for Hugging Face `transformers`:
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Update `.env`:
```dotenv
NLU_MODE=hybrid
LLM_BACKEND=transformers
MODEL_ID=Qwen/Qwen2.5-7B-Instruct
DEVICE=auto
TORCH_DTYPE=bfloat16
LOAD_IN_4BIT=false
```
*(Use `LOAD_IN_4BIT=true` if GPU VRAM is constrained. When `LLM_BACKEND=auto`, the app picks `transformers` automatically whenever CUDA + `transformers` are available, and falls back to `ollama` otherwise.)*

Start the interface:
```bash
streamlit run app/ui.py
```

---

## 3. Automated Tests & Benchmarks

Unit and end-to-end tests stay offline-capable without needing Ollama running:
```powershell
# Full unit + E2E test suite
python -m unittest discover -s tests -v

# Reproducible 5-use-case + edge-case transcript generator
python scripts/run_demo_transcripts.py

# Compare deterministic rule vs live hybrid mode (requires Ollama/GPU running for hybrid)
python scripts/benchmark_nlu.py --modes rule hybrid
```

---

## 4. Troubleshooting Startup Blocks

| Error at Startup | Cause | Fix |
| :--- | :--- | :--- |
| `NLU_MODE='rule' is disabled for app runtime` | `.env` or shell overrides `NLU_MODE=rule` | Set `NLU_MODE=hybrid` (or `llm`) in `.env` and clear any shell `$env:NLU_MODE` |
| `Ollama server is not reachable at http://127.0.0.1:11434` | `ollama serve` was not started first | Run `ollama serve` in Terminal 1, then refresh/restart the app |
| `Ollama model 'qwen2.5:3b' is not pulled locally` | Model weights missing locally | Run `ollama pull qwen2.5:3b` |
| `source=rule_fallback` with `timed out` on `mistral` | `mistral:latest` (~4.8 GB) spills to 100% CPU on 4 GB GPUs and exceeds 90s | Use `OLLAMA_MODEL=qwen2.5:3b` and `OLLAMA_TIMEOUT=120.0` in `.env` |
