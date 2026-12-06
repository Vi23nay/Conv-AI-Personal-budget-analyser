# Personal Budget Assistant — Conversational AI (Phase I)

**Course:** Conversational AI (`S1-26_AIMLCZG521`) — Assignment 1 (Phase I)  
**Project Choice:** #14 Personal Budget Assistant (Finance)  
**Data Policy:** 100% synthetic profiles, rules, and interactive session inputs (zero PII or real credentials).

---

## 1. System Architecture & 4-Member Ownership

| Member | Module | Key Files | Responsibility |
| :--- | :--- | :--- | :--- |
| **Vinay Singh** *(PR #1)* | NLU & Open-Source LLM Extractor | `nlu/extractor.py`, `nlu/llm_extractor.py`, `nlu/rule_extractor.py`, `nlu/taxonomy.py`, `data/taxonomy.json`, `scripts/benchmark_nlu.py` | Intent & entity extraction via `Qwen2.5` (few-shot + JSON schema) with fuzzy typo tolerance, number-grounding checks, and rule fallback |
| **Abhishek Tiwari** *(PR #2)* | Budget Engine, Advisor & Data | `engine/calculator.py`, `engine/advisor.py`, `data/budget_rules.json`, `data/synthetic_profiles.json`, `tests/test_e2e_scenarios.py` | Deterministic budget math, 50/30/20 policy alerts, synthetic profiles/rules (`seed=42`), and E2E scenario suite |
| **Shubham Agarwal** *(PR #3)* | Dialogue Manager & Persistence | `dialogue/state_manager.py`, `dialogue/policy.py`, `dialogue/storage.py` | Multi-turn context tracking, missing-category slot filling, category clarification + custom keyword learning, `undo`/new-month `reset`, SQLite persistence |
| **Sukriti Sukhija** *(PR #4)* | Interface, Preprocessing & Responder | `app/preprocessor.py`, `app/responder.py`, `app/orchestrator.py`, `app/api.py`, `app/ui.py`, `app/cli.py` | Input sanitization/currency normalization (`₹15k`, `1 Lakh`, `20Rs fuel`), REST API, interactive Streamlit UI, CLI, and response formatting |

---

## 2. Setup Instructions

### Local CPU Development Setup
```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux / Prayogshala: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

### Local Laptop LLM Setup (Ollama — e.g., `mistral` or `qwen2.5:3b`)
```bash
# Start Ollama server in one terminal:
ollama serve
# (Optional smaller/faster 4GB-VRAM model): ollama pull qwen2.5:3b
```
In `.env`:
```bash
NLU_MODE=hybrid
LLM_BACKEND=ollama
OLLAMA_URL=http://127.0.0.1:11434
OLLAMA_MODEL=qwen2.5:3b
OLLAMA_TIMEOUT=90.0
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
*(If running on a smaller GPU or saving VRAM, set `LOAD_IN_4BIT=true`. For fast deterministic testing without an LLM, set `NLU_MODE=rule`.)*

---

## 3. Running the Application

1. **Terminal CLI (quickest demo):**
   ```bash
   python -m app.cli
   ```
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
