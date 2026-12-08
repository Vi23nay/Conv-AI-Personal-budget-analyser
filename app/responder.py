"""Member 1: Deterministic response formatter combining actions, summaries, and prompts."""

from __future__ import annotations

from nlu.taxonomy import CategoryTaxonomy
from shared.schemas import BudgetReport, BudgetSnapshot, NLUResult

_HELP_TEXT = (
    "Here is how you can interact with the **Personal Budget Assistant**:  \n"
    "- **Share income:** `'I get 30k'`, `'My monthly salary is 65000'`, `'Income 1.2L'`, or `'Salary 25 LPA'` (annual pay is converted to monthly)  \n"
    "- **Add expenses (amounts, shorthand, or %):** `'Rent is 18k, 20Rs fuel, groceries 6000'` or `'15% of income for rent'`  \n"
    "- **Revise or remove:** `'Change rent to 20000'`, `'Add 1500 to groceries'`, `'Remove dining'`  \n"
    "- **Custom items & clarification:** If you enter `'spent 1200 on pet food'`, I will ask which category to assign (or create a custom category and remember the keyword!).  \n"
    "- **Inspect & manage:** `'current budget'`, `'categories'`, `'missing'`, `'undo'`, or `'reset for new month'`"
)


class ResponseGenerator:
    """Formats structured BudgetSnapshot and BudgetReport into clear interactive messages."""

    def __init__(self, taxonomy: CategoryTaxonomy | None = None) -> None:
        self.taxonomy = taxonomy or CategoryTaxonomy()

    def _format_categories_guide(self, custom_keywords: dict[str, str]) -> str:
        lines = [
            "Here are the supported budget categories and example keywords "
            "(plus you can create **custom categories** anytime when prompted):"
        ]
        for entry in self.taxonomy.get_category_guide():
            lines.append(
                f"- **{entry['display_name']}** (`{entry['key']}`, {entry['bucket']}): {entry['keywords']}"
            )
        if custom_keywords:
            mapped = ", ".join(f"'{k}' -> `{v}`" for k, v in custom_keywords.items())
            lines.append(f"- **Learned session keywords:** {mapped}")
        return "  \n".join(lines)

    def _format_clarification_prompt(self, pending: dict) -> str:
        amount = float(pending.get("amount", 0.0))
        is_pct = bool(pending.get("is_percentage", False))
        amt_str = f"{amount:g}% of income" if is_pct else f"INR {amount:,.2f}"
        label = pending.get("unknown_label")
        suggestions = "housing, utilities, groceries, transport, shopping, dining_entertainment, healthcare, insurance, debt_emi, personal_care, savings, other"
        if label:
            return (
                f"Clarification needed: I found **{amt_str}** for **'{label}'**, "
                f"which doesn't match my built-in keywords yet.  \n"
                f"Which category should I assign it to? Reply with a built-in category "
                f"({suggestions}), a **new custom category name** (e.g., `pet_care`), or `'skip'`."
            )
        return (
            f"Clarification needed: I found **{amt_str}**, but I'm not sure which category it belongs to.  \n"
            f"Which category should I record it under (e.g., {suggestions}, or a custom category name), or say `'skip'`?"
        )

    def generate(
        self,
        nlu: NLUResult,
        snapshot: BudgetSnapshot,
        report: BudgetReport,
    ) -> str:
        """Render the final user-facing reply for a completed turn."""
        if nlu.intent == "help":
            return _HELP_TEXT

        if nlu.intent == "greet":
            if report.total_income > 0 or report.total_expenses > 0:
                return (
                    f"Hello! Your current session has Income **INR {report.total_income:,.2f}** "
                    f"and Expenses **INR {report.total_expenses:,.2f}**. "
                    "You can add expenses, say `'current budget'`, or ask `'categories'`."
                )
            return (
                "Hello! Tell me your monthly income and expenses to get started "
                "(e.g., `'Salary is 60k, rent 18k, groceries 6k'`), or ask `'categories'` / `'help'`."
            )

        if nlu.intent == "list_categories":
            return self._format_categories_guide(snapshot.custom_keywords)

        sections: list[str] = []

        if snapshot.actions_taken:
            sections.append(" ".join(snapshot.actions_taken))

        if snapshot.warnings:
            sections.append("Note: " + " ".join(snapshot.warnings))

        if snapshot.show_summary and (report.total_income > 0 or report.total_expenses > 0):
            balance_label = "Surplus" if report.net_balance >= 0 else "Deficit"
            lines = [
                f"**Budget Snapshot:** Income INR {report.total_income:,.2f} | "
                f"Expenses INR {report.total_expenses:,.2f} | "
                f"{balance_label} INR {abs(report.net_balance):,.2f}"
                + (
                    f" (Savings rate: {report.savings_rate_pct:.1f}%)"
                    if report.total_income > 0
                    else ""
                )
            ]
            if report.category_breakdown:
                cat_parts = [
                    f"{self.taxonomy.display_name(cat)}: INR {metric.amount:,.0f}"
                    + (f" ({metric.pct_of_income:.1f}%)" if report.total_income > 0 else "")
                    for cat, metric in report.category_breakdown.items()
                ]
                lines.append("- **Categories:** " + "; ".join(cat_parts))
            if report.total_income > 0 and report.bucket_percentages:
                lines.append(
                    "- **50/30/20 Split:** "
                    f"Needs {report.bucket_percentages.get('needs', 0.0):.1f}% | "
                    f"Wants {report.bucket_percentages.get('wants', 0.0):.1f}% | "
                    f"Savings {report.bucket_percentages.get('savings', 0.0):.1f}%"
                )
            if report.alerts:
                lines.append("- **Alerts:** " + " | ".join(report.alerts))
            if report.recommendations:
                lines.append("- **Recommendation:** " + report.recommendations[0])

            sections.append("  \n".join(lines))

        if snapshot.pending_clarification:
            sections.append(self._format_clarification_prompt(snapshot.pending_clarification))
        elif snapshot.next_prompt_category:
            label = self.taxonomy.display_name(snapshot.next_prompt_category)
            sections.append(
                f"Missing core category ({len(snapshot.missing_categories)} remaining): "
                f"How much do you budget monthly for **{label}**?"
            )
        elif (
            snapshot.missing_categories == []
            and (report.total_income > 0 or report.total_expenses > 0)
            and nlu.intent not in {"reset", "ask_missing"}
        ):
            sections.append(
                "All core categories (housing, utilities, groceries, transport) are recorded. "
                "You can add more categories, ask for `'current budget'`, or revise any amount anytime."
            )

        if not sections:
            return (
                "Tell me your monthly income and expenses (for example, "
                "'Salary is 60000, rent 18000, groceries 6000') or type 'help'."
            )

        return "\n\n".join(sections)
