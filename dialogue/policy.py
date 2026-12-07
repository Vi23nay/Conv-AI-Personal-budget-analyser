"""Member 3: Slot-filling policy and cross-turn category resolution."""

from __future__ import annotations

from typing import Optional

from shared.schemas import DialogueState, ExtractedItem, NLUResult


class DialoguePolicy:
    """Determines missing required categories and resolves implicit turn references."""

    def get_missing_categories(self, state: DialogueState) -> list[str]:
        """Return required categories that have not yet been populated with a positive value."""
        return [
            cat
            for cat in state.required_categories
            if state.expenses.get(cat, 0.0) <= 0.0
        ]

    def select_next_prompt_category(
        self, state: DialogueState, nlu: NLUResult
    ) -> Optional[str]:
        """Choose the next missing category to ask the user about."""
        missing = self.get_missing_categories(state)
        if not missing:
            return None
        if nlu.intent in {"unknown", "help", "greet", "list_categories"} and state.last_asked_category in missing:
            return state.last_asked_category
        return missing[0]

    def resolve_items(
        self, nlu: NLUResult, state: DialogueState
    ) -> tuple[list[ExtractedItem], list[ExtractedItem], list[str]]:
        """Separate resolved category items from items needing user clarification."""
        resolved: list[ExtractedItem] = []
        clarification_needed: list[ExtractedItem] = []
        warnings: list[str] = []

        for item in nlu.items:
            if item.needs_clarification:
                clarification_needed.append(item)
                continue

            category = item.category
            if category is None:
                if nlu.intent == "revise_amount" and state.last_referenced_category:
                    category = state.last_referenced_category
                elif state.last_asked_category:
                    category = state.last_asked_category
                elif state.last_referenced_category:
                    category = state.last_referenced_category

            if category is None:
                clarification_needed.append(item)
                continue

            resolved.append(
                ExtractedItem(
                    category=category,
                    amount=item.amount,
                    operation=item.operation,
                    is_percentage=item.is_percentage,
                    needs_clarification=False,
                    unknown_label=item.unknown_label,
                    raw_mention=item.raw_mention,
                )
            )
        return resolved, clarification_needed, warnings
