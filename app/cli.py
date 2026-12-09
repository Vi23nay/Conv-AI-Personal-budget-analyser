"""Member 1: Interactive terminal CLI for Personal Budget Assistant."""

from __future__ import annotations

import argparse
import sys
import uuid
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.orchestrator import BudgetAssistant


def main() -> None:
    parser = argparse.ArgumentParser(description="Personal Budget Assistant CLI")
    parser.add_argument(
        "--session-id",
        default=f"cli-{uuid.uuid4().hex[:8]}",
        help="Session identifier for multi-turn persistence",
    )
    args = parser.parse_args()

    assistant = BudgetAssistant()
    ok, status_msg = assistant.ensure_llm_ready()
    if not ok:
        print(f"[ERROR] Hybrid/LLM mode required: {status_msg}", file=sys.stderr)
        sys.exit(1)

    print("=" * 64)
    print("Personal Budget Assistant (Phase I) — Type 'help' or 'quit'")
    print(f"Session ID: {args.session_id} | NLU Mode: {assistant.config.nlu_mode} ({status_msg})")
    print("=" * 64)

    while True:
        try:
            user_text = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if user_text.lower() in {"quit", "exit", ":q"}:
            print("Goodbye!")
            break

        response = assistant.handle_turn(args.session_id, user_text)
        print(f"\nAssistant:\n{response.reply_text}")


if __name__ == "__main__":
    main()
