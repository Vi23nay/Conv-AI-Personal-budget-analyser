"""Member 3: Multi-turn DialogueStateManager handling updates, revisions, undo, and reset."""

from __future__ import annotations

from typing import Any, Callable, Optional

from dialogue.policy import DialoguePolicy
from dialogue.storage import SessionStore
from shared.schemas import (
    BudgetSnapshot,
    DialogueState,
    NLUResult,
    PreprocessedInput,
)

MAX_RECENT_TURNS = 200
MAX_UNDO_DEPTH = 10


class DialogueManager:
    """Applies validated NLU outputs to persisted multi-turn budget state."""

    def __init__(
        self,
        store: SessionStore | None = None,
        policy: DialoguePolicy | None = None,
    ) -> None:
        self.store = store or SessionStore()
        self.policy = policy or DialoguePolicy()

    def load_state(self, session_id: str) -> DialogueState:
        return self.store.load(session_id)

    def _push_undo_snapshot(self, state: DialogueState) -> None:
        snapshot = {
            "income": state.income,
            "income_sources": dict(state.income_sources),
            "expenses": dict(state.expenses),
            "last_asked_category": state.last_asked_category,
            "last_referenced_category": state.last_referenced_category,
            "pending_clarification": (
                dict(state.pending_clarification)
                if state.pending_clarification
                else None
            ),
            "custom_keywords": dict(state.custom_keywords),
            "recent_turns": list(state.recent_turns[:-1]),
        }
        state.undo_stack.append(snapshot)
        if len(state.undo_stack) > MAX_UNDO_DEPTH:
            state.undo_stack = state.undo_stack[-MAX_UNDO_DEPTH:]

    def _record_user_turn(self, state: DialogueState, text: str) -> None:
        state.turn_count += 1
        state.recent_turns.append({"role": "user", "text": text})
        if len(state.recent_turns) > MAX_RECENT_TURNS:
            state.recent_turns = state.recent_turns[-MAX_RECENT_TURNS:]

    def record_assistant_turn(self, session_id: str, text: str) -> None:
        """Append assistant reply to recent turn history after response generation."""
        state = self.store.load(session_id)
        state.recent_turns.append({"role": "assistant", "text": text})
        if len(state.recent_turns) > MAX_RECENT_TURNS:
            state.recent_turns = state.recent_turns[-MAX_RECENT_TURNS:]
        self.store.save(state)

    def _apply_income(
        self, state: DialogueState, amount: float, operation: str
    ) -> tuple[Optional[str], Optional[str]]:
        return self._apply_income_source(state, "salary", amount, operation)

    def _apply_income_source(
        self,
        state: DialogueState,
        source: str,
        amount: float,
        operation: str,
    ) -> tuple[Optional[str], Optional[str]]:
        if amount <= 0:
            return None, "Income must be a positive number; existing income was kept unchanged."
        source = source.strip().lower().replace(" ", "_") or "other"
        if not state.income_sources and state.income > 0:
            state.income_sources = {"salary": round(state.income, 2)}
        old_total = state.income
        old_source = state.income_sources.get(source, 0.0)
        if operation == "add":
            new_source = round(old_source + amount, 2)
        elif operation == "subtract":
            if old_source <= 0:
                return None, f"No existing {source} income found to subtract INR {amount:,.2f} from."
            new_source = max(0.0, round(old_source - amount, 2))
        else:
            new_source = round(amount, 2)

        if new_source > 0:
            state.income_sources[source] = new_source
        else:
            state.income_sources.pop(source, None)
        state.income = round(sum(state.income_sources.values()), 2)
        new_total = state.income

        if old_total > 0 and old_total != new_total:
            state.revision_history.append(
                {
                    "turn": state.turn_count,
                    "field": "income" if source == "salary" else f"income:{source}",
                    "old": old_total,
                    "new": new_total,
                }
            )
        source_label = source.replace("_", " ").title()
        if operation == "add" and old_source > 0:
            source_action = f"Added INR {amount:,.2f} to {source_label} income (INR {old_source:,.2f} -> INR {new_source:,.2f})."
        elif operation == "subtract":
            source_action = f"Subtracted INR {amount:,.2f} from {source_label} income (INR {old_source:,.2f} -> INR {new_source:,.2f})."
        elif operation == "set" and old_source > 0 and old_source != new_source:
            source_action = f"Updated {source_label} income from INR {old_source:,.2f} to INR {new_source:,.2f}."
        else:
            source_action = f"Recorded {source_label} income as INR {new_source:,.2f}."

        if source == "salary":
            if operation == "add" and old_total > 0:
                return f"Added INR {amount:,.2f} to monthly income (INR {old_total:,.2f} -> INR {new_total:,.2f}).", None
            if operation == "subtract":
                return f"Subtracted INR {amount:,.2f} from monthly income (INR {old_total:,.2f} -> INR {new_total:,.2f}).", None
            if old_total > 0 and old_total != new_total:
                return f"Updated monthly income from INR {old_total:,.2f} to INR {new_total:,.2f}.", None
            return f"Recorded monthly income as INR {new_total:,.2f}.", None
        return f"{source_action} Total monthly income is now INR {new_total:,.2f}.", None

    def _apply_expense_item(
        self,
        state: DialogueState,
        category: str,
        amount: Optional[float],
        operation: str,
        is_percentage: bool = False,
    ) -> tuple[Optional[str], Optional[str]]:
        old_val = state.expenses.get(category, 0.0)

        if operation == "remove":
            if category in state.expenses:
                del state.expenses[category]
                state.revision_history.append(
                    {"turn": state.turn_count, "field": category, "old": old_val, "new": 0.0}
                )
                state.last_referenced_category = category
                return f"Removed '{category}' (was INR {old_val:,.2f}).", None
            return None, f"No existing expense found under '{category}' to remove."

        if amount is None or amount < 0:
            return (
                None,
                f"Amount for '{category}' must be non-negative; existing value was kept unchanged.",
            )

        pct_note = ""
        if is_percentage:
            if state.income <= 0:
                return (
                    None,
                    f"Please set your monthly income before specifying '{category}' as {amount:g}% of income.",
                )
            if amount > 100:
                return (
                    None,
                    f"Percentage for '{category}' ({amount:g}%) cannot exceed 100% of income.",
                )
            pct_note = f" ({amount:g}% of income)"
            amount = round(state.income * (amount / 100.0), 2)

        if amount == 0 and operation == "set":
            if category in state.expenses:
                del state.expenses[category]
                state.revision_history.append(
                    {"turn": state.turn_count, "field": category, "old": old_val, "new": 0.0}
                )
                state.last_referenced_category = category
                return f"Cleared '{category}' expense (set to 0).", None
            return None, f"Expense for '{category}' must be greater than 0 to add."

        if operation == "subtract":
            if old_val <= 0:
                return (
                    None,
                    f"No existing expense found in '{category}' to subtract INR {amount:,.2f} from.",
                )
            new_val = max(0.0, round(old_val - amount, 2))
            if new_val == 0:
                state.expenses.pop(category, None)
            else:
                state.expenses[category] = new_val
            state.last_referenced_category = category
            state.revision_history.append(
                {"turn": state.turn_count, "field": category, "old": old_val, "new": new_val}
            )
            if new_val == 0:
                return (
                    f"Subtracted INR {amount:,.2f} from '{category}' "
                    f"(cleared from INR {old_val:,.2f} to INR 0.00).",
                    None,
                )
            return (
                f"Subtracted INR {amount:,.2f} from '{category}' "
                f"(INR {old_val:,.2f} -> INR {new_val:,.2f}).",
                None,
            )

        if operation == "add":
            new_val = round(old_val + amount, 2)
            state.expenses[category] = new_val
            state.last_referenced_category = category
            if old_val > 0:
                state.revision_history.append(
                    {"turn": state.turn_count, "field": category, "old": old_val, "new": new_val}
                )
                return (
                    f"Added INR {amount:,.2f} to '{category}' "
                    f"(INR {old_val:,.2f} -> INR {new_val:,.2f}{pct_note}).",
                    None,
                )
            return f"Recorded '{category}' expense as INR {new_val:,.2f}{pct_note}.", None

        new_val = round(amount, 2)
        if new_val == 0:
            state.expenses.pop(category, None)
        else:
            state.expenses[category] = new_val
        state.last_referenced_category = category

        if old_val > 0 and old_val != new_val:
            state.revision_history.append(
                {"turn": state.turn_count, "field": category, "old": old_val, "new": new_val}
            )
            return (
                f"Updated '{category}' from INR {old_val:,.2f} to INR {new_val:,.2f}{pct_note}.",
                None,
            )
        return f"Recorded '{category}' expense as INR {new_val:,.2f}{pct_note}.", None

    def apply_turn(
        self,
        session_id: str,
        preprocessed: PreprocessedInput,
        nlu: NLUResult,
        profile_loader: Callable[[Optional[str]], Optional[tuple[str, dict[str, Any]]]] | None = None,
    ) -> tuple[DialogueState, BudgetSnapshot]:
        """Update session state for one conversational turn and return a BudgetSnapshot."""
        state = self.store.load(session_id)
        self._record_user_turn(state, preprocessed.raw_text)

        actions_taken: list[str] = []
        warnings: list[str] = []
        show_summary = True

        if not preprocessed.is_valid:
            warnings.append(preprocessed.validation_error or "Invalid input received.")
            missing = self.policy.get_missing_categories(state)
            next_cat = (
                self.policy.select_next_prompt_category(state, nlu)
                if state.income > 0 or state.expenses
                else None
            )
            self.store.save(state)
            return state, BudgetSnapshot(
                session_id=session_id,
                income=state.income,
                income_sources=dict(state.income_sources),
                expenses=dict(state.expenses),
                missing_categories=missing,
                next_prompt_category=next_cat,
                actions_taken=actions_taken,
                warnings=warnings,
                show_summary=False,
            )

        if preprocessed.has_negative_number:
            warnings.append(
                "Amounts cannot be negative. Your previous budget values were preserved."
            )
            missing = self.policy.get_missing_categories(state)
            next_cat = (
                self.policy.select_next_prompt_category(state, nlu)
                if state.income > 0 or state.expenses
                else None
            )
            self.store.save(state)
            return state, BudgetSnapshot(
                session_id=session_id,
                income=state.income,
                income_sources=dict(state.income_sources),
                expenses=dict(state.expenses),
                missing_categories=missing,
                next_prompt_category=next_cat,
                actions_taken=actions_taken,
                warnings=warnings,
                show_summary=False,
            )

        if nlu.intent == "reset":
            self._push_undo_snapshot(state)
            state.income = 0.0
            state.income_sources = {}
            state.expenses = {}
            state.last_asked_category = None
            state.last_referenced_category = None
            state.pending_clarification = None
            state.custom_keywords = {}
            state.revision_history = []
            state.recent_turns = []
            actions_taken.append("Reset your budget and chat history for a new month.")
            show_summary = False

        elif nlu.intent == "undo":
            if state.undo_stack:
                prev = state.undo_stack.pop()
                state.income = float(prev["income"])
                state.income_sources = {
                    str(k): float(v)
                    for k, v in prev.get("income_sources", {"salary": state.income}).items()
                }
                state.expenses = dict(prev["expenses"])
                state.last_asked_category = prev["last_asked_category"]
                state.last_referenced_category = prev["last_referenced_category"]
                state.pending_clarification = prev.get("pending_clarification")
                state.custom_keywords = dict(prev.get("custom_keywords", {}))
                if "recent_turns" in prev and prev["recent_turns"]:
                    state.recent_turns = list(prev["recent_turns"])
                actions_taken.append("Reverted the last budget change.")
            else:
                warnings.append("Nothing to undo yet.")
                show_summary = False

        elif nlu.intent == "load_sample":
            loaded = profile_loader(nlu.profile_name) if profile_loader else None
            if loaded is None:
                warnings.append(
                    f"Synthetic profile '{nlu.profile_name}' was not found."
                )
                show_summary = False
            else:
                self._push_undo_snapshot(state)
                profile_key, profile_data = loaded
                state.income = float(profile_data["income"])
                state.income_sources = {"salary": round(state.income, 2)} if state.income > 0 else {}
                state.expenses = {
                    k: float(v) for k, v in profile_data.get("expenses", {}).items()
                }
                state.last_asked_category = None
                state.last_referenced_category = None
                state.pending_clarification = None
                actions_taken.append(
                    f"Loaded synthetic profile '{profile_key}' ({profile_data.get('label', '')})."
                )

        elif nlu.intent == "clarify_category":
            pending = state.pending_clarification
            if not pending:
                warnings.append("There is no pending expense waiting for category clarification.")
                show_summary = False
            elif nlu.profile_name == "cancel":
                state.pending_clarification = None
                actions_taken.append("Skipped the uncategorized expense.")
                show_summary = False
            elif nlu.items and nlu.items[0].category:
                target_cat = nlu.items[0].category
                self._push_undo_snapshot(state)
                state.pending_clarification = None
                action, warn = self._apply_expense_item(
                    state,
                    target_cat,
                    pending.get("amount"),
                    str(pending.get("operation", "set")),
                    is_percentage=bool(pending.get("is_percentage", False)),
                )
                if action:
                    actions_taken.append(action)
                if warn:
                    warnings.append(warn)
                unknown_label = pending.get("unknown_label")
                if unknown_label and not warn:
                    state.custom_keywords[str(unknown_label).lower()] = target_cat
                    actions_taken.append(
                        f"Mapped keyword '{unknown_label}' -> '{target_cat}' for future turns."
                    )
            else:
                warnings.append(
                    "Please reply with a category name (e.g., 'groceries', 'shopping', or a custom name like 'pet_care'), or say 'skip'."
                )
                show_summary = False

        elif nlu.intent in {
            "provide_income",
            "add_expense",
            "revise_amount",
            "remove_expense",
        }:
            has_mutation = bool(nlu.income_sources) or nlu.income_amount is not None or len(nlu.items) > 0
            if has_mutation:
                self._push_undo_snapshot(state)
                state.pending_clarification = None

            if nlu.income_sources:
                for source, amount in nlu.income_sources.items():
                    action, warn = self._apply_income_source(
                        state, source, amount, nlu.income_operation
                    )
                    if action:
                        actions_taken.append(action)
                    if warn:
                        warnings.append(warn)
            elif nlu.income_amount is not None:
                action, warn = self._apply_income(
                    state, nlu.income_amount, nlu.income_operation
                )
                if action:
                    actions_taken.append(action)
                if warn:
                    warnings.append(warn)

            resolved_items, clar_items, resolve_warnings = self.policy.resolve_items(
                nlu, state
            )
            warnings.extend(resolve_warnings)

            for item in resolved_items:
                if item.category is None:
                    continue
                action, warn = self._apply_expense_item(
                    state,
                    item.category,
                    item.amount,
                    item.operation,
                    is_percentage=item.is_percentage,
                )
                if action:
                    actions_taken.append(action)
                if warn:
                    warnings.append(warn)

            if clar_items:
                clar = clar_items[0]
                if clar.amount is not None and clar.amount > 0:
                    state.pending_clarification = {
                        "amount": clar.amount,
                        "operation": clar.operation,
                        "is_percentage": clar.is_percentage,
                        "unknown_label": clar.unknown_label,
                    }
                    if not actions_taken:
                        show_summary = False
                else:
                    warnings.append(
                        "Please specify a valid positive amount and category (e.g., 'Add 1500 to groceries')."
                    )
                    show_summary = False

            if not actions_taken and not warnings and not state.pending_clarification:
                warnings.append(
                    "I understood you want to update your budget, but I couldn't find a category or amount. "
                    "Try something like: 'Rent is 18000' or 'Add 2000 to groceries'."
                )
                show_summary = False

        elif nlu.intent == "greet":
            actions_taken.append("Greeting received.")
            show_summary = False

        elif nlu.intent == "list_categories":
            actions_taken.append("Listed supported categories and keyword mappings.")
            show_summary = False

        elif nlu.intent == "ask_summary":
            actions_taken.append("Generated your current budget summary.")
            show_summary = True

        elif nlu.intent == "ask_missing":
            missing = self.policy.get_missing_categories(state)
            if missing:
                actions_taken.append(
                    "Checked missing essential categories: " + ", ".join(missing) + "."
                )
            else:
                actions_taken.append("All core budget categories are already filled.")
            show_summary = False

        elif nlu.intent == "help":
            actions_taken.append("Provided usage instructions.")
            show_summary = False

        else:
            warnings.append(
                "I couldn't map that to a budget action. You can share income, add or revise "
                "expenses (e.g., 'Salary is 60k, rent 18k'), ask for 'categories', or type 'help'."
            )
            show_summary = False

        missing = self.policy.get_missing_categories(state)
        if state.pending_clarification:
            next_prompt_category = None
        elif state.income > 0 or state.expenses:
            next_prompt_category = self.policy.select_next_prompt_category(state, nlu)
        else:
            next_prompt_category = None
        state.last_asked_category = next_prompt_category
        self.store.save(state)

        return state, BudgetSnapshot(
            session_id=session_id,
            income=state.income,
            income_sources=dict(state.income_sources),
            expenses=dict(state.expenses),
            missing_categories=missing,
            next_prompt_category=next_prompt_category,
            actions_taken=actions_taken,
            warnings=warnings,
            pending_clarification=state.pending_clarification,
            custom_keywords=dict(state.custom_keywords),
            show_summary=show_summary,
        )
