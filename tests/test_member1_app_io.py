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
        for text in ("Salary is 25lpa", "25 LPA", "Income is 25 lakhs per annum"):
            with self.subTest(text=text):
                res = self.preprocessor.process("s1", text)
                self.assertIn("monthly income 208333.33", res.normalized_text)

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
        )
        report = BudgetReport(
            total_income=60000.0,
            total_expenses=18000.0,
            net_balance=42000.0,
            savings_rate_pct=70.0,
            category_breakdown={
                "housing": CategoryMetric("housing", 18000.0, 30.0, 100.0, "needs")
            },
        )
        reply = self.responder.generate(nlu, snapshot, report)
        self.assertIn("Income INR 60,000.00", reply)
        self.assertIn("Utilities & Bills", reply)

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
