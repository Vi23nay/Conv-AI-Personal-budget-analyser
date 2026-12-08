"""Generates reproducible conversation transcripts for all 5 use cases + 2 edge cases."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.orchestrator import BudgetAssistant
from shared.config import get_config


def run_transcripts(nlu_mode: str = "rule") -> str:
    scenarios: list[tuple[str, list[str]]] = [
        (
            "UC1 & UC2: Income, Partial Expenses, and Multi-Turn Missing Category Filling",
            [
                "My monthly salary is ₹65,000, rent is 18k and groceries 6000",
                "3200",
                "2800",
            ],
        ),
        (
            "UC3: Mid-Conversation Budget Revision & Recalculation",
            [
                "Salary is 65000, rent is 18000, groceries 6000",
                "Actually change rent from 18000 to 20000",
                "Add 1500 to groceries",
            ],
        ),
        (
            "UC4: Overspending Household Deficit Alert & Recovery",
            [
                "Load sample profile overspending_household",
                "Change dining to 6000",
            ],
        ),
        (
            "UC5: Category Removal and Undo",
            [
                "Income 50000, rent 15000, netflix 1000",
                "Remove dining entertainment",
                "undo",
            ],
        ),
        (
            "Edge Cases: Negative Amount & Out-of-Domain Query",
            [
                "Change rent to -5000",
                "What is the weather in Pilani today?",
            ],
        ),
    ]

    with tempfile.TemporaryDirectory() as tmp:
        cfg = get_config()
        demo_cfg = type(cfg)(
            **{
                **cfg.__dict__,
                "nlu_mode": nlu_mode,
                "session_db_path": Path(tmp) / "transcript_demo.db",
            }
        )
        assistant = BudgetAssistant(config=demo_cfg)
        lines: list[str] = []

        for idx, (title, turns) in enumerate(scenarios, start=1):
            sid = f"demo-{idx}"
            lines.append(f"=== {title} ===")
            for user_msg in turns:
                resp = assistant.handle_turn(sid, user_msg)
                lines.append(f"User: {user_msg}")
                lines.append(
                    f"[NLU: intent={resp.nlu_result.intent}, source={resp.nlu_result.source}, "
                    f"latency={resp.nlu_result.latency_ms:.2f}ms]"
                )
                lines.append(f"Assistant:\n{resp.reply_text}")
                lines.append("-" * 60)
            lines.append("")

        return "\n".join(lines)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run Phase I demo transcripts")
    parser.add_argument(
        "--mode",
        default="rule",
        choices=["rule", "hybrid", "llm"],
        help="NLU mode to use for transcript generation",
    )
    args = parser.parse_args()
    output = run_transcripts(nlu_mode=args.mode)
    print(output)
