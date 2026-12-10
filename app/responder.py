"""Member 1: Deterministic response formatter combining actions, summaries, and prompts."""

from __future__ import annotations

from nlu.taxonomy import CategoryTaxonomy
from shared.schemas import BudgetReport, BudgetSnapshot, NLUResult

_HELP_TEXT = (
    "Here is how you can interact with the **Personal Budget Assistant**:  \n"
    "- **Track multiple income sources:** `'Salary 60k, stocks 10k, freelance 20k'`; also supports `'I get 30k'` and `'Salary 25 LPA'` (annual pay is converted to monthly)  \n"
    "- **Add expenses (amounts, shorthand, recurring, or %):** `'Rent is 18k, groceries 6000'`, `'500 every day on coffee'`, `'2k per week on restaurants'`, or `'15% of income for rent'`. Daily/weekly amounts are converted to monthly averages.  \n"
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

    def _format_calculation_breakdown(
        self, snapshot: BudgetSnapshot, report: BudgetReport
    ) -> str:
        """Show concise arithmetic behind the monthly totals and percentages."""
        lines = ["**Calculation details:**"]
        sources = {
            source: amount
            for source, amount in snapshot.income_sources.items()
            if amount > 0
        }
        if sources and abs(sum(sources.values()) - report.total_income) < 0.02:
            income_terms = [
                f"{source.replace('_', ' ').title()} INR {amount:,.2f}"
                for source, amount in sorted(sources.items())
            ]
            income_formula = " + ".join(income_terms)
        else:
            income_formula = f"INR {report.total_income:,.2f}"
        lines.append(
            f"- **Monthly income:** {income_formula} = INR {report.total_income:,.2f}."
        )

        expense_terms = [
            f"{self.taxonomy.display_name(category)} INR {amount:,.2f}"
            for category, amount in sorted(snapshot.expenses.items())
            if amount > 0
        ]
        expense_formula = " + ".join(expense_terms) if expense_terms else "INR 0.00"
        lines.append(
            f"- **Monthly expenses:** {expense_formula} = INR {report.total_expenses:,.2f}."
        )
        balance_label = "surplus" if report.net_balance >= 0 else "deficit"
        lines.append(
            f"- **Net balance:** INR {report.total_income:,.2f} income - "
            f"INR {report.total_expenses:,.2f} expenses = "
            f"INR {abs(report.net_balance):,.2f} {balance_label}."
        )

        if report.total_income > 0:
            planned_savings = report.category_breakdown.get("savings")
            planned_savings_amount = planned_savings.amount if planned_savings else 0.0
            unallocated_surplus = max(report.net_balance, 0.0)
            lines.append(
                f"- **Savings rate:** (planned savings INR {planned_savings_amount:,.2f} + "
                f"unallocated surplus INR {unallocated_surplus:,.2f}) / "
                f"income INR {report.total_income:,.2f} * 100 = "
                f"{report.savings_rate_pct:.1f}%."
            )
            for category, metric in report.category_breakdown.items():
                lines.append(
                    f"- **{self.taxonomy.display_name(category)} share of income:** "
                    f"INR {metric.amount:,.2f} / INR {report.total_income:,.2f} * 100 "
                    f"= {metric.pct_of_income:.1f}%."
                )
            for bucket in ("needs", "wants", "savings"):
                amount = report.bucket_totals.get(bucket, 0.0)
                percentage = report.bucket_percentages.get(bucket, 0.0)
                lines.append(
                    f"- **{bucket.title()} bucket:** INR {amount:,.2f} / "
                    f"INR {report.total_income:,.2f} income * 100 = {percentage:.1f}%."
                )
        return "  \n".join(lines)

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
        if nlu.frequency_note:
            sections.append(nlu.frequency_note)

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
            if snapshot.income_sources:
                source_parts = [
                    f"{source.replace('_', ' ').title()}: INR {amount:,.0f}"
                    for source, amount in sorted(snapshot.income_sources.items())
                ]
                lines.append("- **Income sources:** " + "; ".join(source_parts))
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
            sections.append(self._format_calculation_breakdown(snapshot, report))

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
