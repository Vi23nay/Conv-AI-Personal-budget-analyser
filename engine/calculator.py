"""Member 4: Deterministic budget calculation engine (zero LLM arithmetic)."""

from __future__ import annotations

import json
from pathlib import Path

from shared.config import get_config
from shared.schemas import BudgetReport, BudgetSnapshot, CategoryMetric


class BudgetCalculator:
    """Computes category totals, net balance, and 50/30/20 bucket splits."""

    def __init__(self, taxonomy_path: Path | None = None) -> None:
        cfg = get_config()
        path = taxonomy_path or cfg.taxonomy_path
        data = json.loads(path.read_text(encoding="utf-8"))
        self._bucket_map: dict[str, str] = {
            cat: meta.get("bucket", "wants")
            for cat, meta in data.get("categories", {}).items()
        }

    def get_bucket(self, category: str) -> str:
        """Return the 50/30/20 bucket ('needs', 'wants', or 'savings') for a category."""
        return self._bucket_map.get(category, "wants")

    def calculate(self, snapshot: BudgetSnapshot) -> BudgetReport:
        """Compute deterministic totals, percentages, and category metrics from a snapshot."""
        income = max(0.0, float(snapshot.income))
        expenses = {k: max(0.0, float(v)) for k, v in snapshot.expenses.items() if v > 0}
        total_expenses = sum(expenses.values())
        net_balance = income - total_expenses

        planned_savings = expenses.get("savings", 0.0)
        unallocated_surplus = max(net_balance, 0.0)
        effective_savings = planned_savings + unallocated_surplus
        savings_rate_pct = (effective_savings / income * 100.0) if income > 0 else 0.0

        bucket_totals: dict[str, float] = {"needs": 0.0, "wants": 0.0, "savings": 0.0}
        breakdown: dict[str, CategoryMetric] = {}

        for category, amount in sorted(expenses.items()):
            bucket = self.get_bucket(category)
            bucket_totals[bucket] = bucket_totals.get(bucket, 0.0) + amount
            pct_income = (amount / income * 100.0) if income > 0 else 0.0
            pct_exp = (amount / total_expenses * 100.0) if total_expenses > 0 else 0.0
            breakdown[category] = CategoryMetric(
                category=category,
                amount=round(amount, 2),
                pct_of_income=round(pct_income, 2),
                pct_of_expenses=round(pct_exp, 2),
                bucket=bucket,
            )

        bucket_totals["savings"] = round(bucket_totals["savings"] + unallocated_surplus, 2)
        bucket_percentages = {
            bucket: round((val / income * 100.0) if income > 0 else 0.0, 2)
            for bucket, val in bucket_totals.items()
        }

        return BudgetReport(
            total_income=round(income, 2),
            total_expenses=round(total_expenses, 2),
            net_balance=round(net_balance, 2),
            savings_rate_pct=round(savings_rate_pct, 2),
            category_breakdown=breakdown,
            bucket_totals={k: round(v, 2) for k, v in bucket_totals.items()},
            bucket_percentages=bucket_percentages,
        )
