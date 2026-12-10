"""Member 1 tests: InputPreprocessor and ResponseGenerator."""

from __future__ import annotations

import unittest

from app.preprocessor import MAX_INPUT_CHARS, InputPreprocessor
from app.responder import ResponseGenerator
from shared.schemas import BudgetReport, BudgetSnapshot, CategoryMetric, NLUResult


class TestMember1AppIO(unittest.TestCase):
    def setUp(self) -> None:
        self.preprocessor = InputPreprocessor()
        self.responder = ResponseGenerator()

    def test_currency_and_shorthand_normalization(self) -> None:
        res = self.preprocessor.process("s1", "My salary is ₹65,000 and rent is 18k")
        self.assertTrue(res.is_valid)
        self.assertFalse(res.has_negative_number)
        self.assertEqual(res.normalized_text, "My salary is 65000 and rent is 18000")

    def test_lakh_shorthand_normalization(self) -> None:
        res = self.preprocessor.process("s1", "Income is 1.2L and housing 25k")
        self.assertTrue(res.is_valid)
        self.assertEqual(res.normalized_text, "Income is 120000 and housing 25000")

    def test_lpa_normalizes_to_monthly_income(self) -> None:
        for text in ("Salary is 25lpa", "25 LPA"):
            with self.subTest(text=text):
                res = self.preprocessor.process("s1", text)
                self.assertIn("monthly income 208333.33", res.normalized_text)

        spelled_out = self.preprocessor.process("s1", "Income is 25 lakhs per annum")
        self.assertEqual(spelled_out.normalized_text, "Income is 208333.33 per month")

    def test_annual_amount_normalization_preserves_expense_context(self) -> None:
        expense = self.preprocessor.process(
            "s1", "My utilities cost around 3 lakhs per year"
        )
        self.assertEqual(
            expense.normalized_text,
            "My utilities cost around 25000 per month",
        )

        salary = self.preprocessor.process("s1", "My salary is 25 lakhs per year")
        self.assertEqual(salary.normalized_text, "My salary is 208333.33 per month")

    def test_rejects_empty_and_oversized_input(self) -> None:
        empty = self.preprocessor.process("s1", "   ")
        self.assertFalse(empty.is_valid)
        self.assertIsNotNone(empty.validation_error)

        too_long = self.preprocessor.process("s1", "a" * (MAX_INPUT_CHARS + 1))
        self.assertFalse(too_long.is_valid)

    def test_detects_negative_number_without_false_positive_on_wifi(self) -> None:
        neg = self.preprocessor.process("s1", "Rent is -5000")
        self.assertTrue(neg.has_negative_number)

        wifi = self.preprocessor.process("s1", "My wi-fi bill is 1200")
        self.assertFalse(wifi.has_negative_number)

    def test_response_generator_formats_summary_and_missing_prompt(self) -> None:
        nlu = NLUResult(intent="add_expense", confidence=0.9, source="rule")
        snapshot = BudgetSnapshot(
            session_id="s1",
            income=60000.0,
            expenses={"housing": 18000.0},
            missing_categories=["utilities", "groceries", "transport"],
            next_prompt_category="utilities",
            actions_taken=["Recorded 'housing' expense as INR 18,000.00."],
            income_sources={"salary": 60000.0},
        )
        report = BudgetReport(
            total_income=60000.0,
            total_expenses=18000.0,
            net_balance=42000.0,
            savings_rate_pct=70.0,
            category_breakdown={
                "housing": CategoryMetric("housing", 18000.0, 30.0, 100.0, "needs")
            },
            bucket_totals={"needs": 18000.0, "wants": 0.0, "savings": 42000.0},
            bucket_percentages={"needs": 30.0, "wants": 0.0, "savings": 70.0},
        )
        reply = self.responder.generate(nlu, snapshot, report)
        self.assertIn("Income INR 60,000.00", reply)
        self.assertIn("Utilities & Bills", reply)
        self.assertIn("Salary INR 60,000.00 = INR 60,000.00", reply)
        self.assertIn("Housing & Rent INR 18,000.00 = INR 18,000.00", reply)
        self.assertIn("INR 60,000.00 income - INR 18,000.00 expenses = INR 42,000.00 surplus", reply)
        self.assertIn("INR 18,000.00 / INR 60,000.00 * 100 = 30.0%", reply)
        self.assertIn("**Calculation details:**", reply)

    def test_greeting_uses_original_onboarding_message(self) -> None:
        nlu = NLUResult(intent="greet", confidence=0.9, source="rule")
        snapshot = BudgetSnapshot(
            session_id="s1",
            income=0.0,
            expenses={},
            missing_categories=["housing", "utilities", "groceries", "transport"],
            next_prompt_category=None,
        )
        report = BudgetReport(
            total_income=0.0,
            total_expenses=0.0,
            net_balance=0.0,
            savings_rate_pct=0.0,
        )
        reply = self.responder.generate(nlu, snapshot, report)
        self.assertTrue(reply.startswith("Hello! Tell me your monthly income and expenses"))
        self.assertIn("Tell me your monthly income and expenses to get started", reply)

    def test_currency_attached_to_amount_preserves_word_boundaries(self) -> None:
        res = self.preprocessor.process("s1", "20Rs fuel and Rs.500 for cars")
        self.assertTrue(res.is_valid)
        self.assertEqual(res.normalized_text, "20 fuel and 500 for cars")

    def test_rupee_slash_dash_suffix_normalization(self) -> None:
        res = self.preprocessor.process("s1", "ice cream eat 750/- and Rs. 1,200/- snacks 15k/-")
        self.assertTrue(res.is_valid)
        self.assertEqual(res.normalized_text, "ice cream eat 750 and 1200 snacks 15000")


if __name__ == "__main__":
    unittest.main()
