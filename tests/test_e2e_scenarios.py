"""End-to-end scenario tests (D4): 5 core use cases + 3 negative/edge-case tests."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from app.orchestrator import BudgetAssistant
from shared.config import get_config


class TestEndToEndScenarios(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        base_cfg = get_config()
        test_cfg = type(base_cfg)(
            **{
                **base_cfg.__dict__,
                "nlu_mode": "rule",
                "session_db_path": Path(self._tmp.name) / "e2e.db",
            }
        )
        self.assistant = BudgetAssistant(config=test_cfg)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    # Scenario 1: Collect synthetic income & initial expenses
    def test_uc1_initial_income_and_partial_expenses(self) -> None:
        resp = self.assistant.handle_turn(
            "uc1", "My monthly salary is ₹65,000, rent is 18k and groceries 6000"
        )
        self.assertEqual(resp.report.total_income, 65000.0)
        self.assertEqual(resp.report.total_expenses, 24000.0)
        self.assertEqual(resp.report.net_balance, 41000.0)
        self.assertIn("utilities", resp.snapshot.missing_categories)

    # Scenario 2: Proactive missing-category questioning & multi-turn context retention
    def test_uc2_proactive_missing_categories_multi_turn(self) -> None:
        r1 = self.assistant.handle_turn("uc2", "Salary is 60000, rent 15000")
        self.assertEqual(r1.snapshot.next_prompt_category, "utilities")

        r2 = self.assistant.handle_turn("uc2", "3000")
        self.assertEqual(r2.snapshot.expenses["utilities"], 3000.0)
        self.assertEqual(r2.snapshot.next_prompt_category, "groceries")

        r3 = self.assistant.handle_turn("uc2", "6500")
        self.assertEqual(r3.snapshot.expenses["groceries"], 6500.0)
        self.assertEqual(r3.snapshot.next_prompt_category, "transport")

        r4 = self.assistant.handle_turn("uc2", "2500")
        self.assertEqual(r4.snapshot.expenses["transport"], 2500.0)
        self.assertEqual(r4.snapshot.missing_categories, [])
        self.assertIsNone(r4.snapshot.next_prompt_category)

    # Scenario 3: Mid-conversation revision & recalculation
    def test_uc3_revision_and_recalculation(self) -> None:
        self.assistant.handle_turn("uc3", "Income 70000, rent 15000, groceries 5000")
        r2 = self.assistant.handle_turn("uc3", "Actually change rent from 15000 to 20000")
        self.assertEqual(r2.snapshot.expenses["housing"], 20000.0)
        self.assertEqual(r2.report.net_balance, 45000.0)

        r3 = self.assistant.handle_turn("uc3", "Add 1500 to groceries")
        self.assertEqual(r3.snapshot.expenses["groceries"], 6500.0)
        self.assertEqual(r3.report.total_expenses, 26500.0)

    # Scenario 4: Synthetic profile load & deficit alert + recovery
    def test_uc4_deficit_alert_and_actionable_recommendation(self) -> None:
        r1 = self.assistant.handle_turn("uc4", "Load sample profile overspending_household")
        self.assertLess(r1.report.net_balance, 0.0)
        self.assertTrue(any("Budget deficit" in a for a in r1.report.alerts))
        self.assertTrue(len(r1.report.recommendations) > 0)

        # User acts on recommendation by reducing dining_entertainment
        r2 = self.assistant.handle_turn("uc4", "Change dining to 6000")
        self.assertGreater(r2.report.net_balance, 0.0)

    # Scenario 5: Remove category & undo last change
    def test_uc5_remove_and_undo(self) -> None:
        self.assistant.handle_turn("uc5", "Income 50000, rent 15000, netflix 1000")
        r2 = self.assistant.handle_turn("uc5", "Remove dining entertainment")
        self.assertNotIn("dining_entertainment", r2.snapshot.expenses)

        r3 = self.assistant.handle_turn("uc5", "undo")
        self.assertEqual(r3.snapshot.expenses.get("dining_entertainment"), 1000.0)

    # Negative / Edge Test 1: Negative monetary input
    def test_edge1_negative_amount_rejected_safely(self) -> None:
        self.assistant.handle_turn("edge1", "Salary 50000, rent 15000")
        r2 = self.assistant.handle_turn("edge1", "Change rent to -12000")
        self.assertEqual(r2.snapshot.expenses["housing"], 15000.0)
        self.assertTrue(len(r2.snapshot.warnings) > 0)
        self.assertIn("cannot be negative", r2.reply_text.lower())

    # Negative / Edge Test 2: Empty / whitespace input
    def test_edge2_empty_input_handled_gracefully(self) -> None:
        r = self.assistant.handle_turn("edge2", "   ")
        self.assertTrue(len(r.snapshot.warnings) > 0)
        self.assertIn("non-empty", r.reply_text.lower())

    # Negative / Edge Test 3: Out-of-domain query
    def test_edge3_out_of_domain_query_does_not_corrupt_state(self) -> None:
        self.assistant.handle_turn("edge3", "Salary 60000, rent 18000")
        r2 = self.assistant.handle_turn("edge3", "What is the weather in Pilani today?")
        self.assertEqual(r2.nlu_result.intent, "unknown")
        self.assertEqual(r2.snapshot.income, 60000.0)
        self.assertEqual(r2.snapshot.expenses["housing"], 18000.0)
        self.assertTrue(len(r2.snapshot.warnings) > 0)

    # Scenario / Edge 4: Percentage-of-income expense resolution
    def test_percentage_of_income_expense_resolution(self) -> None:
        r_no_inc = self.assistant.handle_turn(
            "pct1", "15% of my total income is being used as House Rent"
        )
        self.assertTrue(len(r_no_inc.snapshot.warnings) > 0)
        self.assertNotIn("housing", r_no_inc.snapshot.expenses)

        self.assistant.handle_turn("pct2", "My salary is 50000")
        r_with_inc = self.assistant.handle_turn(
            "pct2", "15% of my total income is being used as House Rent"
        )
        self.assertEqual(r_with_inc.snapshot.expenses.get("housing"), 7500.0)
        self.assertEqual(r_with_inc.report.net_balance, 42500.0)

    # Scenario / Edge 5: Currency attachment, interactive queries, and clarification flow
    def test_interactive_currency_categories_and_clarification_e2e(self) -> None:
        self.assistant.handle_turn("int-1", "hi")
        self.assistant.handle_turn("int-1", "Salary 50000, rent 10k")
        r_fuel = self.assistant.handle_turn("int-1", "20Rs fuel")
        self.assertEqual(r_fuel.snapshot.expenses.get("transport"), 20.0)
        self.assertEqual(r_fuel.snapshot.expenses.get("housing"), 10000.0)

        r_cur = self.assistant.handle_turn("int-1", "current budget")
        self.assertEqual(r_cur.nlu_result.intent, "ask_summary")
        self.assertIn("Budget Snapshot", r_cur.reply_text)

        r_cats = self.assistant.handle_turn("int-1", "Can we add more categories?")
        self.assertEqual(r_cats.nlu_result.intent, "list_categories")
        self.assertIn("Insurance", r_cats.reply_text)

        r_clar = self.assistant.handle_turn("int-1", "spent 1200 on pet supplies")
        self.assertIn("Clarification needed", r_clar.reply_text)
        r_resolved = self.assistant.handle_turn("int-1", "other")
        self.assertEqual(r_resolved.snapshot.expenses.get("other"), 1200.0)
        self.assertEqual(r_resolved.snapshot.custom_keywords.get("pet supplies"), "other")

    # Scenario / Edge 6: Incremental add, subtract, and explicit replace operations
    def test_incremental_add_subtract_and_replace_operations(self) -> None:
        self.assistant.handle_turn("ops-1", "Salary is 50000, transport is 1000, groceries is 4000")

        # Incremental spending ("20Rs fuel", "spent 500 on groceries") adds instead of replacing
        r_add1 = self.assistant.handle_turn("ops-1", "20Rs fuel")
        self.assertEqual(r_add1.snapshot.expenses.get("transport"), 1020.0)
        self.assertIn("Added INR 20.00", r_add1.reply_text)

        r_add2 = self.assistant.handle_turn("ops-1", "spent 500 on groceries")
        self.assertEqual(r_add2.snapshot.expenses.get("groceries"), 4500.0)

        # Explicit subtraction ("subtract 300 from transport", "reduce groceries by 1000")
        r_sub1 = self.assistant.handle_turn("ops-1", "subtract 300 from transport")
        self.assertEqual(r_sub1.snapshot.expenses.get("transport"), 720.0)
        self.assertIn("Subtracted INR 300.00", r_sub1.reply_text)

        r_sub2 = self.assistant.handle_turn("ops-1", "reduce groceries by 1000")
        self.assertEqual(r_sub2.snapshot.expenses.get("groceries"), 3500.0)

        # Explicit replacement ("change transport to 1500") replaces the full category value
        r_set = self.assistant.handle_turn("ops-1", "change transport to 1500")
        self.assertEqual(r_set.snapshot.expenses.get("transport"), 1500.0)
        self.assertIn("Updated 'transport'", r_set.reply_text)

        # Subtracting from missing category warns gracefully
        r_warn = self.assistant.handle_turn("ops-1", "subtract 200 from shopping")
        self.assertTrue(len(r_warn.snapshot.warnings) > 0)
        self.assertNotIn("shopping", r_warn.snapshot.expenses)

        # Income add & subtract
        r_inc_add = self.assistant.handle_turn("ops-1", "add 5000 to salary")
        self.assertEqual(r_inc_add.snapshot.income, 55000.0)
        r_inc_sub = self.assistant.handle_turn("ops-1", "reduce salary by 2000")
        self.assertEqual(r_inc_sub.snapshot.income, 53000.0)

    # Scenario / Edge 7: Approximate bare slot reply preserves income and fills asked category
    def test_approximate_bare_slot_reply_fills_asked_category(self) -> None:
        r1 = self.assistant.handle_turn("slot-1", "monthly income : 1L")
        self.assertEqual(r1.snapshot.income, 100000.0)
        self.assertEqual(r1.snapshot.next_prompt_category, "housing")

        r2 = self.assistant.handle_turn("slot-1", "something around 10 K")
        self.assertEqual(r2.snapshot.income, 100000.0)
        self.assertEqual(r2.snapshot.expenses.get("housing"), 10000.0)
        self.assertEqual(r2.snapshot.next_prompt_category, "utilities")

    # Scenario / Edge 8: Greeting with salary & staff salary expense
    def test_greeting_with_salary_and_driver_salary_e2e(self) -> None:
        r1 = self.assistant.handle_turn(
            "vinay-1", "Hi my name is Vinay and monthly salary is 1 Lakh rs"
        )
        self.assertEqual(r1.snapshot.income, 100000.0)
        self.assertEqual(r1.snapshot.next_prompt_category, "housing")

        self.assistant.handle_turn("vinay-1", "10 k rent")
        self.assistant.handle_turn("vinay-1", "5K")
        self.assistant.handle_turn("vinay-1", "10K")

        r5 = self.assistant.handle_turn("vinay-1", "5k fuel and 10K driver salary")
        self.assertEqual(r5.snapshot.income, 100000.0)
        self.assertEqual(r5.snapshot.expenses.get("transport"), 5000.0)
        self.assertEqual(r5.snapshot.expenses.get("domestic_help"), 10000.0)
        self.assertNotIn("savings", r5.snapshot.expenses)
        self.assertEqual(r5.report.total_expenses, 40000.0)
        self.assertEqual(r5.report.net_balance, 60000.0)

    # Scenario / Edge 9: Persisted chat history & reset for new month expenses
    def test_persisted_chat_history_and_new_month_reset_e2e(self) -> None:
        self.assistant.handle_turn("month-1", "Salary 80000, rent 20000")
        self.assistant.handle_turn("month-1", "3000")
        self.assistant.handle_turn("month-1", "7000")
        state_before = self.assistant.get_state("month-1")
        self.assertEqual(len(state_before.recent_turns), 6)

        r_reset = self.assistant.handle_turn("month-1", "reset it for new month expenses")
        self.assertEqual(r_reset.nlu_result.intent, "reset")
        state_after = self.assistant.get_state("month-1")
        self.assertEqual(state_after.income, 0.0)
        self.assertEqual(state_after.expenses, {})
        # Only the reset assistant confirmation remains for the fresh month
        self.assertEqual(len(state_after.recent_turns), 1)
        self.assertEqual(state_after.recent_turns[0]["role"], "assistant")

    # Scenario / Edge 10: Conversational 'I get 30k' income phrasing
    def test_i_get_income_e2e(self) -> None:
        r = self.assistant.handle_turn("inc-get", "I get 30k")
        self.assertEqual(r.nlu_result.intent, "provide_income")
        self.assertEqual(r.snapshot.income, 30000.0)

    # Scenario / Edge 11: Custom keyword variants + Indian '/-' rupee suffix
    def test_custom_keyword_variants_and_rupee_slash_dash_e2e(self) -> None:
        self.assistant.handle_turn("ice-1", "Salary 100k")
        r_unk = self.assistant.handle_turn("ice-1", "icecream eat 500")
        self.assertIsNotNone(r_unk.snapshot.pending_clarification)

        r_clar = self.assistant.handle_turn("ice-1", "dining_entertainment")
        self.assertIsNone(r_clar.snapshot.pending_clarification)
        self.assertEqual(r_clar.snapshot.custom_keywords.get("icecream"), "dining_entertainment")
        self.assertEqual(r_clar.snapshot.expenses.get("dining_entertainment"), 500.0)

        r_bare = self.assistant.handle_turn("ice-1", "ice cream 5000")
        self.assertIsNone(r_bare.snapshot.pending_clarification)
        self.assertEqual(r_bare.snapshot.expenses.get("dining_entertainment"), 5500.0)

        r_hyph = self.assistant.handle_turn("ice-1", "ice-creams 1000")
        self.assertIsNone(r_hyph.snapshot.pending_clarification)
        self.assertEqual(r_hyph.snapshot.expenses.get("dining_entertainment"), 6500.0)

        r_spaced = self.assistant.handle_turn("ice-1", "ice cream eat 750/-")
        self.assertIsNone(r_spaced.snapshot.pending_clarification)
        self.assertEqual(r_spaced.snapshot.expenses.get("dining_entertainment"), 7250.0)

    # Scenario / Edge 12: Percentage-of-salary answer to missing core category prompt
    def test_percentage_of_salary_slot_reply_e2e(self) -> None:
        r1 = self.assistant.handle_turn("pct-slot", "Salary is 100000")
        self.assertEqual(r1.snapshot.next_prompt_category, "housing")

        r2 = self.assistant.handle_turn("pct-slot", "10% of my salary")
        self.assertIsNone(r2.snapshot.pending_clarification)
        self.assertEqual(r2.snapshot.expenses.get("housing"), 10000.0)
        self.assertEqual(r2.snapshot.next_prompt_category, "utilities")

    # Scenario / Edge 13: Multi-source income (LPA + freelancing)
    def test_multi_source_income_lpa_and_freelancing_e2e(self) -> None:
        r = self.assistant.handle_turn(
            "inc-multi",
            "my package is 12LPA and additionally i also earn 50K more via freelancing",
        )
        self.assertEqual(r.nlu_result.intent, "provide_income")
        self.assertEqual(r.snapshot.income, 150000.0)


if __name__ == "__main__":
    unittest.main()
