"""Member 1: Streamlit conversational interface for Personal Budget Assistant."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import streamlit as st

from app.orchestrator import BudgetAssistant
from shared.schemas import BudgetSnapshot

DEFAULT_SESSION_ID = "ui-default"

WELCOME_MESSAGE = {
    "role": "assistant",
    "content": (
        "Hello! I am your **Personal Budget Assistant**. Share your monthly "
        "income and expenses (e.g., `'Salary 60k, stocks 10k, freelance 20k'`, `'I get 30k'`, or `'Salary 65k, rent 18k'`), "
        "mention recurring spending (`'I spend 500 every day on coffee'`, `'2k per week on restaurants'`) "
        "or percentages (`'15% of income for rent'`), or ask `'categories'` / `'help'`. "
        "Daily and weekly spending is converted to an average monthly amount. "
        "Your chat and budget are saved automatically across page reloads until you ask to reset for a new month."
    ),
}

st.set_page_config(
    page_title="Personal Budget Assistant",
    page_icon="💰",
    layout="wide",
)


@st.cache_resource
def get_assistant() -> BudgetAssistant:
    return BudgetAssistant()


assistant = get_assistant()
_llm_ok, _llm_status = assistant.ensure_llm_ready()
if not _llm_ok:
    st.title("Personal Budget Assistant (Phase I)")
    st.error(f"Hybrid / LLM mode is required to run this application.\n\n{_llm_status}")
    st.markdown("Run the pre-flight setup from `RUNBOOK.md`, then refresh this page:")
    st.code(
        "ollama serve\n"
        "ollama pull qwen2.5:3b\n"
        "# Ensure .env has NLU_MODE=hybrid and OLLAMA_MODEL=qwen2.5:3b",
        language="bash",
    )
    st.cache_resource.clear()
    st.stop()

if "session_id" not in st.session_state:
    url_sid = st.query_params.get("session")
    if isinstance(url_sid, list):
        url_sid = url_sid[0] if url_sid else None
    resolved_sid = str(url_sid).strip() if url_sid else DEFAULT_SESSION_ID
    st.session_state.session_id = resolved_sid or DEFAULT_SESSION_ID

if st.query_params.get("session") != st.session_state.session_id:
    st.query_params["session"] = st.session_state.session_id

if "messages" not in st.session_state:
    saved_state = assistant.get_state(st.session_state.session_id)
    restored = [
        {"role": turn["role"], "content": turn["text"]}
        for turn in saved_state.recent_turns
        if turn.get("role") in {"user", "assistant"} and turn.get("text")
    ]
    st.session_state.messages = [WELCOME_MESSAGE, *restored]

if "last_nlu_meta" not in st.session_state:
    st.session_state.last_nlu_meta = None
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None


def _enqueue_user_message(text: str) -> None:
    """Append user query immediately and schedule interactive processing on rerun."""
    st.session_state.messages.append({"role": "user", "content": text})
    st.session_state.pending_prompt = text
    st.rerun()


is_busy = st.session_state.pending_prompt is not None

with st.sidebar:
    st.header("Budget Controls")
    active_model = (
        assistant.config.ollama_model
        if assistant.nlu.active_backend == "ollama"
        else assistant.config.model_id
    )
    st.caption(
        f"Session: `{st.session_state.session_id}` | "
        f"NLU: `{assistant.config.nlu_mode}` (`{assistant.nlu.active_backend}:{active_model}`)"
    )
    if st.session_state.last_nlu_meta:
        meta = st.session_state.last_nlu_meta
        st.caption(
            f"Last turn: `{meta['source']}` | intent `{meta['intent']}` | {meta['latency_ms']:.0f} ms"
        )
        if meta.get("error"):
            st.warning(f"LLM fallback reason: {meta['error']}")

    col_btn1, col_btn2 = st.columns(2)
    if col_btn1.button("Summary", use_container_width=True, disabled=is_busy):
        _enqueue_user_message("current budget")
    if col_btn2.button(
        "Reset New Month",
        use_container_width=True,
        disabled=is_busy,
        help="Clear budget and chat history to start a new month",
    ):
        st.session_state.pending_prompt = None
        resp = assistant.reset_session(st.session_state.session_id)
        st.session_state.messages = [
            WELCOME_MESSAGE,
            {"role": "assistant", "content": resp.reply_text},
        ]
        st.session_state.last_nlu_meta = None
        st.rerun()

    state = assistant.get_state(st.session_state.session_id)
    snapshot = BudgetSnapshot(
        session_id=state.session_id,
        income=state.income,
        income_sources=dict(state.income_sources),
        expenses=state.expenses,
        missing_categories=assistant.dialogue.policy.get_missing_categories(state),
        next_prompt_category=state.last_asked_category,
        pending_clarification=state.pending_clarification,
        custom_keywords=dict(state.custom_keywords),
    )
    report = assistant.advisor.evaluate(assistant.calculator.calculate(snapshot))

    st.divider()
    st.subheader("Live Budget Summary")
    col1, col2 = st.columns(2)
    col1.metric("Income", f"INR {report.total_income:,.0f}")
    col2.metric("Expenses", f"INR {report.total_expenses:,.0f}")
    st.metric(
        "Net Balance",
        f"INR {report.net_balance:,.0f}",
        delta=f"{report.savings_rate_pct:.1f}% savings rate" if report.total_income > 0 else None,
    )
    if state.income_sources:
        source_summary = ", ".join(
            f"{source.replace('_', ' ').title()}: INR {amount:,.0f}"
            for source, amount in sorted(state.income_sources.items())
        )
        st.caption("Income sources — " + source_summary)

    if report.total_income > 0 and report.bucket_percentages:
        st.caption(
            f"50/30/20 Split — Needs: {report.bucket_percentages.get('needs', 0.0):.1f}% | "
            f"Wants: {report.bucket_percentages.get('wants', 0.0):.1f}% | "
            f"Savings: {report.bucket_percentages.get('savings', 0.0):.1f}%"
        )

    if report.category_breakdown:
        df = pd.DataFrame(
            [
                {
                    "Category": assistant.taxonomy.display_name(k),
                    "Amount": v.amount,
                    "% Income": v.pct_of_income,
                    "Bucket": v.bucket.title(),
                }
                for k, v in report.category_breakdown.items()
            ]
        )
        st.dataframe(df, use_container_width=True, hide_index=True)

    if snapshot.pending_clarification:
        st.info(
            f"Waiting for category clarification on "
            f"INR {float(snapshot.pending_clarification.get('amount', 0)):,.2f}"
        )
    if snapshot.missing_categories:
        st.warning("Missing core categories: " + ", ".join(snapshot.missing_categories))
    if report.alerts:
        for alert in report.alerts:
            st.error(alert)

    with st.expander("Categories & Keyword Mapping"):
        guide_df = pd.DataFrame(assistant.taxonomy.get_category_guide())
        st.dataframe(
            guide_df[["key", "bucket", "keywords"]],
            use_container_width=True,
            hide_index=True,
        )
        if state.custom_keywords:
            st.caption(
                "Learned session keywords: "
                + ", ".join(f"{k} → {v}" for k, v in state.custom_keywords.items())
            )

st.title("Personal Budget Assistant (Phase I)")
st.caption(
    "Interactive task-oriented budget assistant — supports 17+ categories, custom keyword learning, "
    "clarification prompts, and real-time 50/30/20 analysis."
)

# Render full chat history (restored from SQLite on page reload)
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# If a user query is pending, show an interactive loading bubble while the agent processes it
if st.session_state.pending_prompt is not None:
    pending_text = st.session_state.pending_prompt
    with st.chat_message("assistant"):
        with st.spinner("Analyzing your query and updating budget..."):
            resp = assistant.handle_turn(st.session_state.session_id, pending_text)
        st.markdown(resp.reply_text)

    if resp.nlu_result.intent == "reset":
        st.session_state.messages = [
            WELCOME_MESSAGE,
            {"role": "assistant", "content": resp.reply_text},
        ]
    else:
        st.session_state.messages.append({"role": "assistant", "content": resp.reply_text})

    st.session_state.last_nlu_meta = {
        "source": resp.nlu_result.source,
        "intent": resp.nlu_result.intent,
        "latency_ms": resp.nlu_result.latency_ms,
        "error": resp.nlu_result.error_reason,
    }
    st.session_state.pending_prompt = None
    st.rerun()

# Interactive quick-reply chips when clarification is pending and idle
state_live = assistant.get_state(st.session_state.session_id)
if state_live.pending_clarification:
    st.caption("Quick assign category for pending expense:")
    quick_cols = st.columns(5)
    for col, cat_key in zip(
        quick_cols, ["groceries", "transport", "shopping", "dining_entertainment", "other"]
    ):
        if col.button(assistant.taxonomy.display_name(cat_key), key=f"clar_{cat_key}"):
            _enqueue_user_message(cat_key)

if prompt := st.chat_input(
    "Enter income, expenses, revisions, or 'reset for new month'...",
    disabled=is_busy,
):
    _enqueue_user_message(prompt)
