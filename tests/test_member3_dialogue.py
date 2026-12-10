"""Member 3 tests: DialogueManager, DialoguePolicy, and SQLite SessionStore."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from app.preprocessor import InputPreprocessor
from dialogue.state_manager import DialogueManager
from dialogue.storage import SessionStore
from nlu.rule_extractor import RuleNLUExtractor


class TestMember3Dialogue(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "test_sessions.db"
        self.store = SessionStore(db_path=self.db_path)
        self.dialogue = DialogueManager(store=self.store)
        self.prep = InputPreprocessor()
        self.nlu = RuleNLUExtractor()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _run(self, sid: str, text: str):
        p = self.prep.process(sid, text)
        state = self.dialogue.load_state(sid)
        n = self.nlu.extract(
            p.normalized_text,
            last_asked_category=state.last_asked_category,
            last_referenced_category=state.last_referenced_category,
            pending_clarification=state.pending_clarification,
            custom_keywords=state.custom_keywords,
        )
        return self.dialogue.apply_turn(sid, p, n)

    def test_multi_turn_missing_category_prompt_and_implicit_answer(self) -> None:
        _, snap1 = self._run("u1", "My salary is 60k and rent is 18k")
        self.assertEqual(snap1.next_prompt_category, "utilities")

        # User replies with bare number; should bind to utilities
        state2, snap2 = self._run("u1", "3200")
        self.assertEqual(state2.expenses.get("utilities"), 3200.0)
        self.assertEqual(snap2.next_prompt_category, "groceries")

    def test_pronoun_revision_and_undo(self) -> None:
        self._run("u2", "Salary is 50000, groceries 5000")
        state2, _ = self._run("u2", "Make it 6500")
        self.assertEqual(state2.expenses.get("groceries"), 6500.0)
        self.assertEqual(len(state2.revision_history), 1)

        state3, _ = self._run("u2", "undo")
        self.assertEqual(state3.expenses.get("groceries"), 5000.0)

    def test_negative_input_preserves_prior_state(self) -> None:
        self._run("u3", "Salary 50000, rent 15000")
        state_after, snap_after = self._run("u3", "Change rent to -5000")
        self.assertEqual(state_after.expenses.get("housing"), 15000.0)
        self.assertTrue(len(snap_after.warnings) > 0)

    def test_persistence_across_store_instances(self) -> None:
        self._run("persist-1", "Salary 70000, rent 20000")
        reopened = SessionStore(db_path=self.db_path).load("persist-1")
        self.assertEqual(reopened.income, 70000.0)
        self.assertEqual(reopened.expenses.get("housing"), 20000.0)

    def test_multiple_income_sources_persist_update_and_undo(self) -> None:
        state1, _ = self._run("income-sources", "Salary 60k, stocks 10k, freelance 20k")
        self.assertEqual(state1.income, 90000.0)
        self.assertEqual(
            state1.income_sources,
            {"salary": 60000.0, "stocks": 10000.0, "freelance": 20000.0},
        )

        reopened = SessionStore(db_path=self.db_path).load("income-sources")
        self.assertEqual(reopened.income_sources, state1.income_sources)

        state2, _ = self._run("income-sources", "Update stock dividends to 12k")
        self.assertEqual(state2.income, 92000.0)
        self.assertEqual(state2.income_sources["stocks"], 12000.0)

        state3, _ = self._run("income-sources", "undo")
        self.assertEqual(state3.income, 90000.0)
        self.assertEqual(state3.income_sources, state1.income_sources)

    def test_old_scalar_income_session_migrates_to_salary_source(self) -> None:
        from shared.schemas import DialogueState

        migrated = DialogueState.from_dict({"session_id": "legacy-income", "income": 65000})
        self.assertEqual(migrated.income_sources, {"salary": 65000.0})

    def test_clarification_flow_learns_custom_keyword_and_category(self) -> None:
        self._run("clar-1", "Salary 60000, rent 18000")
        s1, snap1 = self._run("clar-1", "spent 1200 on pet supplies")
        self.assertIsNotNone(snap1.pending_clarification)
        self.assertEqual(snap1.pending_clarification["unknown_label"], "pet supplies")

        # User creates a custom category 'pet_care'
        s2, snap2 = self._run("clar-1", "pet care")
        self.assertIsNone(snap2.pending_clarification)
        self.assertEqual(s2.expenses.get("pet_care"), 1200.0)
        self.assertEqual(s2.custom_keywords.get("pet supplies"), "pet_care")

        # Subsequent turn automatically resolves 'pet supplies' using learned mapping
        s3, _ = self._run("clar-1", "add 800 to pet supplies")
        self.assertEqual(s3.expenses.get("pet_care"), 2000.0)

    def test_chat_history_persists_until_new_month_reset(self) -> None:
        for idx in range(7):
            self._run("hist-1", f"add {100 + idx} to groceries")
        reopened = SessionStore(db_path=self.db_path).load("hist-1")
        self.assertEqual(len(reopened.recent_turns), 7)

        s_reset, _ = self._run("hist-1", "reset it for new month expenses")
        self.assertEqual(s_reset.income, 0.0)
        self.assertEqual(s_reset.expenses, {})
        self.assertEqual(s_reset.recent_turns, [])


if __name__ == "__main__":
    unittest.main()
