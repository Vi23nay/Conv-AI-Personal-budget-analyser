# Personal Budget Assistant — Conversational AI (Phase I)

**Course:** Conversational AI (`S1-26_AIMLCZG521`) — Assignment 1 (Phase I)  
**Project Choice:** #14 Personal Budget Assistant (Finance)  
**Data Policy:** 100% synthetic profiles, rules, and interactive session inputs (zero PII or real credentials).

---

## 1. System Architecture & 4-Member Ownership

| Member | Module | Key Files | Responsibility |
| :--- | :--- | :--- | :--- |
| **Vinay Singh** | NLU & Open-Source LLM Extractor | `nlu/extractor.py`, `nlu/llm_extractor.py`, `nlu/rule_extractor.py`, `nlu/taxonomy.py`, `data/taxonomy.json`, `scripts/benchmark_nlu.py` | Intent & entity extraction via `Qwen2.5` (few-shot + JSON schema) with fuzzy typo tolerance, number-grounding checks, and rule fallback |
| **Abhishek Tiwari** | Budget Engine, Advisor & Data | `engine/calculator.py`, `engine/advisor.py`, `data/budget_rules.json`, `data/synthetic_profiles.json`, `tests/test_e2e_scenarios.py` | Deterministic budget math, 50/30/20 policy alerts, synthetic profiles/rules (`seed=42`), and E2E scenario suite |
| **Shubham Agarwal** | Dialogue Manager & Persistence | `dialogue/state_manager.py`, `dialogue/policy.py`, `dialogue/storage.py` | Multi-turn context tracking, missing-category slot filling, category clarification + custom keyword learning, `undo`/new-month `reset`, SQLite persistence |
| **Sukriti Sukhija** | Interface, Preprocessing & Responder | `app/preprocessor.py`, `app/responder.py`, `app/orchestrator.py`, `app/api.py`, `app/ui.py`, `app/cli.py` | Input sanitization/currency normalization (`₹15k`, `1 Lakh`, `20Rs fuel`), REST API, interactive Streamlit UI, CLI, and response formatting |

---

## 2. Setup Instructions & Startup Runbook

> **Mandatory Pre-Flight Order:** Follow **[RUNBOOK.md](RUNBOOK.md)** before starting the app. The runtime (`app/ui.py`, `app/cli.py`, `app/api.py`) defaults to **`NLU_MODE=hybrid`** and blocks startup if `NLU_MODE=rule` or if the LLM backend (`ollama` / `transformers`) is unreachable.

### Local CPU / Laptop Setup (`Ollama` + `qwen2.5:3b`)
```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux / Prayogshala: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
ollama pull qwen2.5:3b
```
Start Ollama in Terminal 1 before launching the app:
```bash
ollama serve
```
`.env` / default configuration:
```bash
NLU_MODE=hybrid
LLM_BACKEND=auto
OLLAMA_URL=http://127.0.0.1:11434
OLLAMA_MODEL=qwen2.5:3b
OLLAMA_TIMEOUT=120.0
```

### BITS Prayogshala GPU Setup (`Qwen/Qwen2.5-7B-Instruct`)
In `.env` (or environment variables), enable Hugging Face GPU inference:
```bash
NLU_MODE=hybrid
LLM_BACKEND=transformers
MODEL_ID=Qwen/Qwen2.5-7B-Instruct
DEVICE=auto
TORCH_DTYPE=bfloat16
LOAD_IN_4BIT=false
```
*(If running on a smaller GPU or saving VRAM, set `LOAD_IN_4BIT=true`. Interactive entrypoints enforce `hybrid`/`llm`; offline `unittest` and benchmark scripts can still exercise `rule` explicitly.)*

---

## 3. Running the Application

1. **Terminal CLI (quickest demo):**
   ```bash
   python -m app.cli
   ```
   Record separate monthly income streams in one message, for example:
   `Salary 60000, stocks 10000, freelance 20000`. The assistant keeps each
   source separately and uses their sum for budget calculations.
2. **Streamlit Web UI:**
   ```bash
   streamlit run app/ui.py
   ```
3. **Callable REST API (`http://127.0.0.1:8000`):**
   ```bash
   python -m app.api
   # or with uvicorn when FastAPI is installed:
   uvicorn app.api:app --host 127.0.0.1 --port 8000
   ```
4. **Generate All 5 Use-Case + Edge-Case Transcripts:**
   ```bash
   python scripts/run_demo_transcripts.py
   ```
5. **Run the Reproducible NLU Benchmark (25 labeled cases across `rule`, `llm`, `hybrid`):**
   ```bash
   python scripts/benchmark_nlu.py --modes rule llm hybrid
   ```

---

## 4. Running Tests

Run all unit and end-to-end tests (works with standard library `unittest` or `pytest`):
```bash
python -m unittest discover -s tests -v
# or
pytest -v
```

Run individual member test suites for the demo video:
- **Vinay Singh (NLU & LLM):** `python -m unittest tests/test_member2_nlu.py -v`
- **Abhishek Tiwari (Budget Engine & E2E):** `python -m unittest tests/test_member4_engine.py tests/test_e2e_scenarios.py -v`
- **Shubham Agarwal (Dialogue & Persistence):** `python -m unittest tests/test_member3_dialogue.py -v`
- **Sukriti Sukhija (Interface, I/O & Responder):** `python -m unittest tests/test_member1_app_io.py -v`
