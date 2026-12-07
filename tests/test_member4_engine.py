"""Member 4 tests: BudgetCalculator, BudgetAdvisor, and synthetic profiles."""

from __future__ import annotations

import unittest

from engine.advisor import BudgetAdvisor
from engine.calculator import BudgetCalculator
from shared.schemas import BudgetSnapshot


class TestMember4Engine(unittest.TestCase):
    def setUp(self) -> None:
        self.calc = BudgetCalculator()
        self.advisor = BudgetAdvisor()

    def test_balanced_budget_calculations(self) -> None:
        snap = BudgetSnapshot(
            session_id="e1",
            income=100000.0,
            expenses={
                "housing": 25000.0,
                "utilities": 4000.0,
                "groceries": 8000.0,
                "transport": 3000.0,
                "dining_entertainment": 8000.0,
            },
            missing_categories=[],
            next_prompt_category=None,
        )
        report = self.advisor.evaluate(self.calc.calculate(snap))
        self.assertEqual(report.total_expenses, 48000.0)
        self.assertEqual(report.net_balance, 52000.0)
        self.assertEqual(report.savings_rate_pct, 52.0)
        self.assertEqual(report.alerts, [])

    def test_deficit_and_high_housing_alerts(self) -> None:
        loaded = self.advisor.get_profile("overspending_household")
        self.assertIsNotNone(loaded)
        _, profile = loaded
        snap = BudgetSnapshot(
            session_id="e2",
            income=profile["income"],
            expenses=profile["expenses"],
            missing_categories=[],
            next_prompt_category=None,
        )
        report = self.advisor.evaluate(self.calc.calculate(snap))
        self.assertLess(report.net_balance, 0.0)
        joined_alerts = " ".join(report.alerts)
        self.assertIn("Budget deficit", joined_alerts)
        self.assertIn("Housing is", joined_alerts)
        self.assertTrue(len(report.recommendations) > 0)

    def test_recalculation_after_revision(self) -> None:
        snap_before = BudgetSnapshot(
            session_id="e3",
            income=50000.0,
            expenses={"housing": 20000.0, "groceries": 5000.0},
            missing_categories=["utilities", "transport"],
            next_prompt_category="utilities",
        )
        r1 = self.calc.calculate(snap_before)
        self.assertEqual(r1.net_balance, 25000.0)

        snap_after = BudgetSnapshot(
            session_id="e3",
            income=50000.0,
            expenses={"housing": 15000.0, "groceries": 7000.0},
            missing_categories=["utilities", "transport"],
            next_prompt_category="utilities",
        )
        r2 = self.calc.calculate(snap_after)
        self.assertEqual(r2.net_balance, 28000.0)


if __name__ == "__main__":
    unittest.main()
