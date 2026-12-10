"""Member 2 tests: CategoryTaxonomy, RuleNLUExtractor, LLM JSON parser, and eval set."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from unittest.mock import patch

from app.preprocessor import InputPreprocessor
from nlu.extractor import NLUExtractor
from nlu.llm_extractor import OllamaNLUExtractor, parse_llm_json_payload
from nlu.rule_extractor import RuleNLUExtractor
from nlu.taxonomy import CategoryTaxonomy
from shared.config import get_config


class TestMember2NLU(unittest.TestCase):
    def setUp(self) -> None:
        self.taxonomy = CategoryTaxonomy()
        self.nlu = RuleNLUExtractor(self.taxonomy)
        self.preprocessor = InputPreprocessor()

    def test_synonym_normalization(self) -> None:
        self.assertEqual(self.taxonomy.normalize_category("EB bill"), "utilities")
        self.assertEqual(self.taxonomy.normalize_category("house rent"), "housing")
        self.assertEqual(self.taxonomy.normalize_category("swiggy"), "dining_entertainment")

    def test_multi_entity_income_and_expenses(self) -> None:
        prep = self.preprocessor.process(
            "s1", "I earn 75k per month and pay 18k for rent and 6000 for groceries"
        )
        res = self.nlu.extract(prep.normalized_text)
        self.assertEqual(res.income_amount, 75000.0)
        cats = {item.category: item.amount for item in res.items}
        self.assertEqual(cats.get("housing"), 18000.0)
        self.assertEqual(cats.get("groceries"), 6000.0)

    def test_multiple_named_income_sources_and_income_plus_expense(self) -> None:
        normalized = self.preprocessor.process(
            "s1", "Salary 60k, stocks 10k, freelance 20k, rent 18k"
        ).normalized_text
        res = self.nlu.extract(normalized)
        self.assertEqual(res.intent, "add_expense")
        self.assertEqual(res.income_amount, 90000.0)
        self.assertEqual(
            res.income_sources,
            {"salary": 60000.0, "stocks": 10000.0, "freelance": 20000.0},
        )
        self.assertEqual([(item.category, item.amount) for item in res.items], [("housing", 18000.0)])

    def test_annual_utility_cost_is_monthly_expense_not_income(self) -> None:
        normalized = self.preprocessor.process(
            "s1", "My utilities cost around 3 lakhs per year"
        ).normalized_text
        res = self.nlu.extract(normalized, last_asked_category="utilities")
        self.assertEqual(res.intent, "add_expense")
        self.assertIsNone(res.income_amount)
        self.assertEqual(len(res.items), 1)
        self.assertEqual(res.items[0].category, "utilities")
        self.assertEqual(res.items[0].amount, 25000.0)

        annual_salary = self.preprocessor.process(
            "s1", "My salary is 25 lakhs per year"
        ).normalized_text
        salary_result = self.nlu.extract(annual_salary)
        self.assertEqual(salary_result.intent, "provide_income")
        self.assertAlmostEqual(salary_result.income_amount, 2500000.0 / 12.0, places=2)

    def test_rent_received_from_other_house_is_income_not_housing_expense(self) -> None:
        normalized = self.preprocessor.process(
            "s1",
            "I get a rent of 30k from my another house. And i pay 20k for rent",
        ).normalized_text
        result = self.nlu.extract(normalized, last_asked_category="utilities")
        self.assertEqual(result.intent, "add_expense")
        self.assertEqual(result.income_amount, 30000.0)
        self.assertEqual(result.income_sources, {"rental": 30000.0})
        self.assertEqual(
            [(item.category, item.amount) for item in result.items],
            [("housing", 20000.0)],
        )

    def test_hybrid_corrects_llm_adding_collected_rent_as_housing_expense(self) -> None:
        from shared.schemas import ExtractedItem, NLUResult

        class BothRentsAsExpensesLLM:
            def extract(self, *args, **kwargs):
                return NLUResult(
                    intent="add_expense",
                    income_amount=30000.0,
                    items=[
                        ExtractedItem(category="housing", amount=30000.0, operation="add"),
                        ExtractedItem(category="housing", amount=20000.0, operation="add"),
                    ],
                    source="llm",
                )

        cfg = get_config()
        hybrid_cfg = type(cfg)(**{**cfg.__dict__, "nlu_mode": "hybrid"})
        extractor = NLUExtractor(config=hybrid_cfg, llm_extractor=BothRentsAsExpensesLLM())
        normalized = self.preprocessor.process(
            "s1",
            "I get a rent of 30k from my another house. And i pay 20k for rent",
        ).normalized_text
        result = extractor.extract(normalized, last_asked_category="utilities")
        self.assertEqual(result.income_sources, {"rental": 30000.0})
        self.assertEqual(result.income_amount, 30000.0)
        self.assertEqual(
            [(item.category, item.amount) for item in result.items],
            [("housing", 20000.0)],
        )

    def test_stock_purchases_remain_expenses_not_income(self) -> None:
        normalized = self.preprocessor.process("s1", "I invested 10k in stocks").normalized_text
        res = self.nlu.extract(normalized)
        self.assertIsNone(res.income_amount)
        self.assertEqual(res.items[0].category, "savings")
        self.assertEqual(res.items[0].amount, 10000.0)

    def test_weekly_expenses_convert_to_average_monthly_amounts(self) -> None:
        text = (
            "I go out mostly once a week and i spend around 2k in restaurants "
            "and 3k for comedy shows/movies etc."
        )
        normalized = self.preprocessor.process("s1", text).normalized_text
        result = NLUExtractor(config=get_config()).extract(normalized)
        self.assertAlmostEqual(result.items[0].amount, 2000.0 * 4.0, places=2)
        self.assertAlmostEqual(result.items[1].amount, 3000.0 * 4.0, places=2)
        self.assertIn("4 weeks per month", result.frequency_note or "")

    def test_daily_expenses_convert_to_average_monthly_amounts(self) -> None:
        normalized = self.preprocessor.process(
            "s1", "I spend 500 every day on coffee"
        ).normalized_text
        result = NLUExtractor(config=get_config()).extract(normalized)
        self.assertAlmostEqual(result.items[0].amount, 500.0 * 30.0, places=2)
        self.assertIn("30 days per month", result.frequency_note or "")

        twice_daily = self.preprocessor.process(
            "s1", "I spend 100 twice a day on coffee"
        ).normalized_text
        twice_result = NLUExtractor(config=get_config()).extract(twice_daily)
        self.assertAlmostEqual(twice_result.items[0].amount, 200.0 * 30.0, places=2)

    def test_weekly_income_sources_convert_to_monthly_without_scaling_monthly_salary(self) -> None:
        extractor = NLUExtractor(config=get_config())
        weekly = self.preprocessor.process(
            "s1", "I get stock bonus of avg 5k per week"
        ).normalized_text
        weekly_result = extractor.extract(weekly)
        self.assertAlmostEqual(weekly_result.income_sources["stocks"], 5000.0 * 4.0, places=2)
        self.assertAlmostEqual(weekly_result.income_amount, 5000.0 * 4.0, places=2)

        twice_weekly = self.preprocessor.process(
            "s1", "I get a stocks bonus of 5k twice a week"
        ).normalized_text
        twice_result = extractor.extract(twice_weekly)
        self.assertAlmostEqual(twice_result.income_sources["stocks"], 10000.0 * 4.0, places=2)

        daily = self.preprocessor.process(
            "s1", "I get a 100 bonus from stocks every day"
        ).normalized_text
        daily_result = extractor.extract(daily)
        self.assertAlmostEqual(daily_result.income_sources["stocks"], 100.0 * 30.0, places=2)

        mixed = self.preprocessor.process(
            "s1", "Salary 60k per month and stocks bonus 5k per week"
        ).normalized_text
        mixed_result = extractor.extract(mixed)
        self.assertEqual(mixed_result.income_sources["salary"], 60000.0)
        self.assertAlmostEqual(mixed_result.income_sources["stocks"], 5000.0 * 4.0, places=2)
        self.assertAlmostEqual(mixed_result.income_amount, 60000.0 + 5000.0 * 4.0, places=2)

    def test_nonweekly_expense_and_income_are_not_scaled(self) -> None:
        normalized = self.preprocessor.process("s1", "Salary 60k and rent 20k").normalized_text
        result = NLUExtractor(config=get_config()).extract(normalized)
        self.assertEqual(result.income_amount, 60000.0)
        self.assertEqual(result.items[0].amount, 20000.0)
        self.assertIsNone(result.frequency_note)

    def test_hybrid_corrects_stock_income_misclassified_as_savings(self) -> None:
        from shared.schemas import ExtractedItem, NLUResult

        class StocksAsSavingsLLM:
            def extract(self, *args, **kwargs):
                return NLUResult(
                    intent="add_expense",
                    items=[ExtractedItem(category="savings", amount=10000.0)],
                    source="llm",
                )

        cfg = get_config()
        hybrid_cfg = type(cfg)(**{**cfg.__dict__, "nlu_mode": "hybrid"})
        extractor = NLUExtractor(config=hybrid_cfg, llm_extractor=StocksAsSavingsLLM())
        normalized = self.preprocessor.process("s1", "stocks 10k").normalized_text
        res = extractor.extract(normalized)
        self.assertEqual(res.intent, "provide_income")
        self.assertEqual(res.income_amount, 10000.0)
        self.assertEqual(res.income_sources, {"stocks": 10000.0})
        self.assertEqual(res.items, [])

    def test_hybrid_corrects_annual_utility_cost_misclassified_as_income(self) -> None:
        from shared.schemas import NLUResult

        class AnnualExpenseAsIncomeLLM:
            def extract(self, *args, **kwargs):
                return NLUResult(
                    intent="provide_income",
                    income_amount=41666.67,
                    source="llm",
                )

        cfg = get_config()
        hybrid_cfg = type(cfg)(**{**cfg.__dict__, "nlu_mode": "hybrid"})
        extractor = NLUExtractor(config=hybrid_cfg, llm_extractor=AnnualExpenseAsIncomeLLM())
        normalized = self.preprocessor.process(
            "s1", "My utilities cost around 3 lakhs per year"
        ).normalized_text
        res = extractor.extract(normalized, last_asked_category="utilities")
        self.assertEqual(res.intent, "add_expense")
        self.assertIsNone(res.income_amount)
        self.assertEqual(res.items[0].category, "utilities")
        self.assertEqual(res.items[0].amount, 25000.0)

    def test_from_to_revision_extracts_new_amount(self) -> None:
        res = self.nlu.extract("Actually change my rent from 15000 to 18000")
        self.assertEqual(res.intent, "revise_amount")
        self.assertEqual(len(res.items), 1)
        self.assertEqual(res.items[0].category, "housing")
        self.assertEqual(res.items[0].amount, 18000.0)

    def test_llm_json_parser_handles_markdown_fences(self) -> None:
        raw = """```json
        {"intent": "revise_amount", "income_amount": null, "income_operation": "set",
         "items": [{"category": "rent", "amount": 20000, "operation": "set"}],
         "profile_name": null, "confidence": 0.94}
        ```"""
        parsed = parse_llm_json_payload(raw, self.taxonomy)
        self.assertEqual(parsed.intent, "revise_amount")
        self.assertEqual(parsed.source, "llm")
        self.assertEqual(parsed.items[0].category, "housing")
        self.assertEqual(parsed.items[0].amount, 20000.0)

    def test_llm_json_parser_reads_named_income_sources(self) -> None:
        parsed = parse_llm_json_payload(
            json.dumps(
                {
                    "intent": "provide_income",
                    "income_amount": 90000,
                    "income_operation": "set",
                    "income_sources": {"salary": 60000, "stocks": 10000, "freelance": 20000},
                    "items": [],
                    "profile_name": None,
                    "confidence": 0.95,
                }
            ),
            self.taxonomy,
        )
        self.assertEqual(parsed.income_sources, {"salary": 60000.0, "stocks": 10000.0, "freelance": 20000.0})

    def test_hybrid_mode_falls_back_gracefully_when_llm_fails(self) -> None:
        class BrokenLLM:
            def extract(self, *args, **kwargs):
                raise RuntimeError("Simulated GPU unavailable")

        cfg = get_config()
        hybrid_cfg = type(cfg)(**{**cfg.__dict__, "nlu_mode": "hybrid"})
        extractor = NLUExtractor(config=hybrid_cfg, llm_extractor=BrokenLLM())  # type: ignore[arg-type]
        res = extractor.extract("My salary is 60000")
        self.assertEqual(res.source, "rule_fallback")
        self.assertEqual(res.income_amount, 60000.0)

    def test_hybrid_does_not_repeat_reset_from_recent_context_on_hi(self) -> None:
        from shared.schemas import NLUResult

        class StaleResetLLM:
            def extract(self, *args, **kwargs):
                return NLUResult(intent="reset", confidence=0.9, source="llm")

        cfg = get_config()
        hybrid_cfg = type(cfg)(**{**cfg.__dict__, "nlu_mode": "hybrid"})
        extractor = NLUExtractor(config=hybrid_cfg, llm_extractor=StaleResetLLM())
        res = extractor.extract(
            "Hi",
            recent_turns=[
                {"role": "user", "text": "reset for new month"},
                {"role": "assistant", "text": "Reset your budget and chat history for a new month."},
            ],
        )
        self.assertEqual(res.intent, "greet")
        self.assertEqual(res.income_sources, {})

        # A reset explicitly requested in the current utterance remains valid.
        self.assertEqual(self.nlu.extract("reset for new month").intent, "reset")

    def test_eval_set_accuracy(self) -> None:
        eval_path = Path(__file__).resolve().parent.parent / "data" / "nlu_eval_set.json"
        cases = json.loads(eval_path.read_text(encoding="utf-8"))
        for case in cases:
            prep = self.preprocessor.process("eval", case["text"])
            res = self.nlu.extract(
                prep.normalized_text,
                last_asked_category=case["last_asked_category"],
            )
            self.assertEqual(res.intent, case["expected_intent"], msg=f"Failed on {case['id']}")
            self.assertEqual(res.income_amount, case["expected_income"], msg=f"Failed on {case['id']}")

    def test_percentage_of_income_expense_extraction(self) -> None:
        res = self.nlu.extract("15% of my total income is being used as House Rent")
        self.assertEqual(res.intent, "add_expense")
        self.assertEqual(len(res.items), 1)
        self.assertEqual(res.items[0].category, "housing")
        self.assertEqual(res.items[0].amount, 15.0)
        self.assertTrue(res.items[0].is_percentage)

    def test_new_categories_and_question_guard(self) -> None:
        res_emi = self.nlu.extract("My car loan emi is 8500 and insurance 2000")
        cats = {i.category: i.amount for i in res_emi.items}
        self.assertEqual(cats.get("debt_emi"), 8500.0)
        self.assertEqual(cats.get("insurance"), 2000.0)

        res_q = self.nlu.extract("why you added fuel in Housing & Rent instead of Transport?")
        self.assertEqual(res_q.intent, "unknown")
        self.assertEqual(res_q.items, [])

        self.assertEqual(self.nlu.extract("current budget").intent, "ask_summary")
        self.assertEqual(self.nlu.extract("Can we add more categories?").intent, "list_categories")
        self.assertEqual(self.nlu.extract("hi").intent, "greet")

    def test_unknown_category_triggers_clarification(self) -> None:
        res = self.nlu.extract("spent 1200 on pet supplies", last_asked_category="utilities")
        self.assertEqual(res.intent, "add_expense")
        self.assertEqual(len(res.items), 1)
        self.assertIsNone(res.items[0].category)
        self.assertTrue(res.items[0].needs_clarification)
        self.assertEqual(res.items[0].unknown_label, "pet supplies")
        self.assertEqual(res.items[0].amount, 1200.0)

    def test_operation_classification_add_subtract_set(self) -> None:
        self.assertEqual(self.nlu.extract("20 fuel").items[0].operation, "add")
        self.assertEqual(self.nlu.extract("spent 500 on groceries").items[0].operation, "add")
        self.assertEqual(self.nlu.extract("subtract 300 from transport").items[0].operation, "subtract")
        self.assertEqual(self.nlu.extract("reduce dining by 1000").items[0].operation, "subtract")
        self.assertEqual(self.nlu.extract("change rent to 20000").items[0].operation, "set")
        self.assertEqual(self.nlu.extract("my rent is 18000").items[0].operation, "set")

    def test_ollama_extractor_parses_chat_response(self) -> None:
        class FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self) -> bytes:
                body = {
                    "message": {
                        "content": json.dumps(
                            {
                                "intent": "add_expense",
                                "income_amount": None,
                                "income_operation": "set",
                                "items": [
                                    {
                                        "category": "transport",
                                        "amount": 20,
                                        "operation": "add",
                                        "is_percentage": False,
                                        "needs_clarification": False,
                                        "unknown_label": None,
                                    }
                                ],
                                "profile_name": None,
                                "confidence": 0.93,
                            }
                        )
                    }
                }
                return json.dumps(body).encode("utf-8")

        cfg = get_config()
        ollama_cfg = type(cfg)(**{**cfg.__dict__, "nlu_mode": "hybrid", "llm_backend": "ollama"})
        extractor = NLUExtractor(
            config=ollama_cfg,
            llm_extractor=OllamaNLUExtractor(config=ollama_cfg, taxonomy=self.taxonomy),
        )
        with patch("urllib.request.urlopen", return_value=FakeResp()):
            res = extractor.extract("20 fuel")
        self.assertEqual(res.source, "llm")
        self.assertEqual(res.intent, "add_expense")
        self.assertEqual(res.items[0].category, "transport")
        self.assertEqual(res.items[0].operation, "add")

    def test_hybrid_mode_backfills_dropped_categories(self) -> None:
        from shared.schemas import NLUResult

        class PartialLLM:
            def extract(self, *args, **kwargs):
                return NLUResult(
                    intent="provide_income",
                    income_amount=65000.0,
                    items=[],
                    confidence=0.95,
                    source="llm",
                )

        cfg = get_config()
        hybrid_cfg = type(cfg)(**{**cfg.__dict__, "nlu_mode": "hybrid"})
        extractor = NLUExtractor(config=hybrid_cfg, llm_extractor=PartialLLM())
        res = extractor.extract("My monthly salary is 65000, rent 18000")
        self.assertEqual(res.source, "llm")
        self.assertEqual(res.intent, "add_expense")
        self.assertEqual(res.income_amount, 65000.0)
        self.assertEqual(len(res.items), 1)
        self.assertEqual(res.items[0].category, "housing")
        self.assertEqual(res.items[0].amount, 18000.0)

    def test_llm_needs_clarification_clears_tentative_category(self) -> None:
        raw = json.dumps(
            {
                "intent": "add_expense",
                "income_amount": None,
                "income_operation": "set",
                "items": [
                    {
                        "category": "personal_care",
                        "amount": 1200,
                        "operation": "add",
                        "is_percentage": False,
                        "needs_clarification": True,
                        "unknown_label": "pet supplies",
                    }
                ],
                "profile_name": None,
                "confidence": 0.9,
            }
        )
        parsed = parse_llm_json_payload(raw, self.taxonomy)
        self.assertIsNone(parsed.items[0].category)
        self.assertTrue(parsed.items[0].needs_clarification)
        self.assertEqual(parsed.items[0].unknown_label, "pet supplies")

    def test_hybrid_mode_resolves_clarification_reply_when_llm_misclassifies(self) -> None:
        from shared.schemas import ExtractedItem, NLUResult

        class ConfusedClarificationLLM:
            def extract(self, *args, **kwargs):
                return NLUResult(
                    intent="add_expense",
                    items=[ExtractedItem(category=None, amount=None, needs_clarification=True)],
                    confidence=0.9,
                    source="llm",
                )

        cfg = get_config()
        hybrid_cfg = type(cfg)(**{**cfg.__dict__, "nlu_mode": "hybrid"})
        extractor = NLUExtractor(config=hybrid_cfg, llm_extractor=ConfusedClarificationLLM())
        res = extractor.extract(
            "pet care",
            pending_clarification={"amount": 1200.0, "unknown_label": "pet supplies"},
        )
        self.assertEqual(res.intent, "clarify_category")
        self.assertEqual(res.items[0].category, "pet_care")

    def test_approximate_slot_reply_and_phantom_income_guard(self) -> None:
        from shared.schemas import NLUResult

        prep = self.preprocessor.process("s1", "something around 10 K")
        rule_res = self.nlu.extract(prep.normalized_text, last_asked_category="housing")
        self.assertEqual(rule_res.intent, "add_expense")
        self.assertEqual(len(rule_res.items), 1)
        self.assertIsNone(rule_res.items[0].category)
        self.assertFalse(rule_res.items[0].needs_clarification)
        self.assertEqual(rule_res.items[0].amount, 10000.0)

        class PhantomIncomeLLM:
            def extract(self, *args, **kwargs):
                return NLUResult(
                    intent="provide_income",
                    income_amount=10000.0,
                    items=[],
                    confidence=0.9,
                    source="llm",
                )

        cfg = get_config()
        hybrid_cfg = type(cfg)(**{**cfg.__dict__, "nlu_mode": "hybrid"})
        extractor = NLUExtractor(config=hybrid_cfg, llm_extractor=PhantomIncomeLLM())
        res = extractor.extract("10000", last_asked_category="housing")
        self.assertEqual(res.intent, "add_expense")
        self.assertIsNone(res.income_amount)
        self.assertEqual(res.items[0].amount, 10000.0)
        self.assertFalse(res.items[0].needs_clarification)

    def test_greeting_with_salary_and_third_party_salary_guards(self) -> None:
        from shared.schemas import ExtractedItem, NLUResult

        # 1. Rule checks for third-party salaries
        res_driver = self.nlu.extract("5000 fuel and 10000 driver salary")
        self.assertIsNone(res_driver.income_amount)
        cats = {i.category: i.amount for i in res_driver.items}
        self.assertEqual(cats.get("transport"), 5000.0)
        self.assertEqual(cats.get("domestic_help"), 10000.0)

        res_tutor = self.nlu.extract("tutor salary 4000")
        self.assertIsNone(res_tutor.income_amount)
        self.assertTrue(res_tutor.items[0].needs_clarification)

        # 2. Hybrid mode fixes greeting+income misclassification and driver->savings hallucination
        class MisbehavingLLM:
            def extract(self, text, *args, **kwargs):
                if "Vinay" in text:
                    return NLUResult(
                        intent="greet",
                        items=[ExtractedItem(category=None, amount=100000.0, needs_clarification=True)],
                        profile_name="Vinay",
                        source="llm",
                    )
                return NLUResult(
                    intent="add_expense",
                    items=[
                        ExtractedItem(category="transport", amount=5000.0, operation="add"),
                        ExtractedItem(category="savings", amount=10000.0, operation="set"),
                    ],
                    source="llm",
                )

        cfg = get_config()
        hybrid_cfg = type(cfg)(**{**cfg.__dict__, "nlu_mode": "hybrid"})
        extractor = NLUExtractor(config=hybrid_cfg, llm_extractor=MisbehavingLLM())

        r1 = extractor.extract("Hi my name is Vinay and monthly salary is 100000")
        self.assertEqual(r1.intent, "provide_income")
        self.assertEqual(r1.income_amount, 100000.0)
        self.assertEqual(r1.items, [])
        self.assertIsNone(r1.profile_name)

        r2 = extractor.extract("5000 fuel and 10000 driver salary")
        self.assertIsNone(r2.income_amount)
        cats2 = {i.category: i.amount for i in r2.items}
        self.assertEqual(cats2, {"transport": 5000.0, "domestic_help": 10000.0})

    def test_number_grounding_drops_hallucinated_numbers(self) -> None:
        from shared.schemas import ExtractedItem, NLUResult

        class HallucinatingLLM:
            def extract(self, *args, **kwargs):
                return NLUResult(
                    intent="add_expense",
                    income_amount=99999.0,
                    items=[
                        ExtractedItem(category="housing", amount=18000.0, operation="set"),
                        ExtractedItem(category="groceries", amount=55555.0, operation="add"),
                    ],
                    source="llm",
                )

        cfg = get_config()
        llm_cfg = type(cfg)(**{**cfg.__dict__, "nlu_mode": "llm"})
        extractor = NLUExtractor(config=llm_cfg, llm_extractor=HallucinatingLLM())
        res = extractor.extract("rent is 18000")
        self.assertIsNone(res.income_amount)
        self.assertEqual(len(res.items), 1)
        self.assertEqual(res.items[0].category, "housing")
        self.assertEqual(res.items[0].amount, 18000.0)

    def test_fuzzy_typo_matching_income_and_categories(self) -> None:
        prep_sal = self.preprocessor.process("s1", "my monthly salry is 1Lakh")
        res_sal = self.nlu.extract(prep_sal.normalized_text)
        self.assertEqual(res_sal.intent, "provide_income")
        self.assertEqual(res_sal.income_amount, 100000.0)

        res_groc = self.nlu.extract("grocreis 5000 and elctricity 2500")
        cats = {i.category: i.amount for i in res_groc.items}
        self.assertEqual(cats.get("groceries"), 5000.0)
        self.assertEqual(cats.get("utilities"), 2500.0)

    def test_llm_clarify_category_preserves_category_when_amount_echoed(self) -> None:
        from shared.schemas import ExtractedItem, NLUResult

        class EchoAmountLLM:
            def extract(self, *args, **kwargs):
                return NLUResult(
                    intent="clarify_category",
                    items=[ExtractedItem(category="dining_entertainment", amount=1000.0, operation="set")],
                    source="llm",
                )

        cfg = get_config()
        llm_cfg = type(cfg)(**{**cfg.__dict__, "nlu_mode": "llm"})
        extractor = NLUExtractor(config=llm_cfg, llm_extractor=EchoAmountLLM())
        res = extractor.extract(
            "dining_entertainment",
            pending_clarification={"amount": 1000.0, "unknown_label": "ice-cream eat"},
        )
        self.assertEqual(res.intent, "clarify_category")
        self.assertEqual(len(res.items), 1)
        self.assertEqual(res.items[0].category, "dining_entertainment")
        self.assertIsNone(res.items[0].amount)

        class MisroutedCategoryLLM:
            def extract(self, *args, **kwargs):
                return NLUResult(
                    intent="revise_amount",
                    items=[ExtractedItem(category=None, amount=1000.0, operation="set")],
                    source="llm",
                )

        extractor2 = NLUExtractor(config=llm_cfg, llm_extractor=MisroutedCategoryLLM())
        res2 = extractor2.extract(
            "dining_entertainment",
            pending_clarification={"amount": 1000.0, "unknown_label": "ice-cream eat"},
        )
        self.assertEqual(res2.intent, "clarify_category")
        self.assertEqual(res2.items[0].category, "dining_entertainment")

    def test_numeric_expense_during_pending_clarification_not_trapped(self) -> None:
        from shared.schemas import NLUResult

        class StuckClarificationLLM:
            def extract(self, *args, **kwargs):
                return NLUResult(intent="clarify_category", items=[], source="llm")

        cfg = get_config()
        pend = {"amount": 1000.0, "unknown_label": "ice-cream eat"}
        for mode in ("llm", "hybrid"):
            mode_cfg = type(cfg)(**{**cfg.__dict__, "nlu_mode": mode})
            extractor = NLUExtractor(config=mode_cfg, llm_extractor=StuckClarificationLLM())
            res = extractor.extract("ice cream eat 750", pending_clarification=pend)
            self.assertEqual(res.intent, "add_expense")
            self.assertEqual(res.items[0].amount, 750.0)
            self.assertTrue(res.items[0].needs_clarification)

    def test_custom_keyword_matches_spacing_and_hyphen_variants(self) -> None:
        # 1. Spend verbs like 'eat' are stripped so core noun label ('icecream') is learned
        r_unk = self.nlu.extract("icecream eat 500")
        self.assertTrue(r_unk.items[0].needs_clarification)
        self.assertEqual(r_unk.items[0].unknown_label, "icecream")

        # 2. Compound, hyphenated, plural-lemmatized, and legacy verb-suffixed keys all match
        for ck in (
            {"icecream": "dining_entertainment"},
            {"icecream eat": "dining_entertainment"},
        ):
            for text, expected_amt in (
                ("ice cream 5000", 5000.0),
                ("icecreams 300", 300.0),
                ("ice-cream eat 1000", 1000.0),
                ("ice cream eat 750", 750.0),
            ):
                with self.subTest(ck=ck, text=text):
                    res = self.nlu.extract(text, custom_keywords=ck)
                    self.assertEqual(res.intent, "add_expense")
                    self.assertFalse(res.items[0].needs_clarification)
                    self.assertEqual(res.items[0].category, "dining_entertainment")
                    self.assertEqual(res.items[0].amount, expected_amt)

    def test_lightweight_lemmatization_matches_builtin_plurals(self) -> None:
        res = self.nlu.extract("coffees 250, cabs 400, emis 12000, tuitions 5000")
        cats = {i.category: i.amount for i in res.items}
        self.assertEqual(cats.get("dining_entertainment"), 250.0)
        self.assertEqual(cats.get("transport"), 400.0)
        self.assertEqual(cats.get("debt_emi"), 12000.0)
        self.assertEqual(cats.get("education"), 5000.0)

    def test_percentage_of_salary_binds_to_asked_category(self) -> None:
        from shared.schemas import NLUResult

        rule_res = self.nlu.extract("10% of my salary", last_asked_category="housing")
        self.assertEqual(rule_res.intent, "add_expense")
        self.assertIsNone(rule_res.income_amount)
        self.assertEqual(len(rule_res.items), 1)
        self.assertIsNone(rule_res.items[0].category)
        self.assertEqual(rule_res.items[0].amount, 10.0)
        self.assertTrue(rule_res.items[0].is_percentage)
        self.assertFalse(rule_res.items[0].needs_clarification)

        # Even if LLM misreads '10% of my salary' as income=10, hybrid mode preserves the asked slot reply.
        class MisreadPctLLM:
            def extract(self, *args, **kwargs):
                return NLUResult(intent="provide_income", income_amount=10.0, items=[], source="llm")

        cfg = get_config()
        hybrid_cfg = type(cfg)(**{**cfg.__dict__, "nlu_mode": "hybrid"})
        extractor = NLUExtractor(config=hybrid_cfg, llm_extractor=MisreadPctLLM())
        hyb_res = extractor.extract("10% of my salary", last_asked_category="housing")
        self.assertIsNone(hyb_res.income_amount)
        self.assertEqual(hyb_res.items[0].amount, 10.0)
        self.assertTrue(hyb_res.items[0].is_percentage)
        self.assertFalse(hyb_res.items[0].needs_clarification)

    def test_hybrid_drops_hallucinated_subtract_on_clarification_item(self) -> None:
        from shared.schemas import ExtractedItem, NLUResult

        class SubtractLLM:
            def extract(self, *args, **kwargs):
                return NLUResult(
                    intent="add_expense",
                    items=[
                        ExtractedItem(
                            category=None,
                            amount=1000.0,
                            operation="subtract",
                            needs_clarification=True,
                            unknown_label="icecream",
                        )
                    ],
                    source="llm",
                )

        cfg = get_config()
        hybrid_cfg = type(cfg)(**{**cfg.__dict__, "nlu_mode": "hybrid"})
        extractor = NLUExtractor(config=hybrid_cfg, llm_extractor=SubtractLLM())
        res = extractor.extract("1000 icecream")
        self.assertEqual(res.intent, "add_expense")
        self.assertEqual(res.items[0].operation, "add")
        self.assertTrue(res.items[0].needs_clarification)
        self.assertEqual(res.items[0].unknown_label, "icecream")

    def test_default_config_is_hybrid_and_verify_llm_ready_enforces_runtime_gate(self) -> None:
        import os
        import urllib.error
        from app.orchestrator import BudgetAssistant

        with patch("shared.config._load_dotenv"), patch.dict(os.environ, {}, clear=True):
            default_cfg = get_config()
        self.assertEqual(default_cfg.nlu_mode, "hybrid")
        self.assertEqual(default_cfg.ollama_model, "qwen2.5:3b")
        self.assertEqual(default_cfg.ollama_timeout, 120.0)

        # 1. Rule mode must fail startup gate
        rule_cfg = type(default_cfg)(**{**default_cfg.__dict__, "nlu_mode": "rule"})
        ok_rule, msg_rule = NLUExtractor(config=rule_cfg).verify_llm_ready()
        self.assertFalse(ok_rule)
        self.assertIn("NLU_MODE='rule'", msg_rule)

        # 2. Unreachable Ollama must fail startup gate
        ollama_cfg = type(default_cfg)(**{**default_cfg.__dict__, "nlu_mode": "hybrid", "llm_backend": "ollama"})
        with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("connection refused")):
            ok_down, msg_down = NLUExtractor(config=ollama_cfg).verify_llm_ready()
        self.assertFalse(ok_down)
        self.assertIn("not reachable", msg_down)

        # 3. Missing target model must fail; installed target model must succeed
        class FakeTagsResp:
            def __init__(self, models):
                self._models = models

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self) -> bytes:
                return json.dumps({"models": self._models}).encode("utf-8")

        with patch("urllib.request.urlopen", return_value=FakeTagsResp([{"name": "other:latest"}])):
            ok_missing, msg_missing = NLUExtractor(config=ollama_cfg).verify_llm_ready()
        self.assertFalse(ok_missing)
        self.assertIn("qwen2.5:3b", msg_missing)

        with patch("urllib.request.urlopen", return_value=FakeTagsResp([{"name": "qwen2.5:3b"}])):
            ba = BudgetAssistant(config=ollama_cfg)
            ok_ready, msg_ready = ba.ensure_llm_ready()
        self.assertTrue(ok_ready)
        self.assertIn("hybrid", msg_ready)

    def test_multi_source_income_combines_lpa_and_freelancing(self) -> None:
        from shared.schemas import NLUResult

        prep = self.preprocessor.process(
            "s1", "my package is 12LPA and additionally i also earn 50K more via freelancing"
        )
        rule_res = self.nlu.extract(prep.normalized_text)
        self.assertEqual(rule_res.intent, "provide_income")
        self.assertEqual(rule_res.income_amount, 150000.0)
        self.assertEqual(rule_res.income_operation, "set")
        self.assertEqual(rule_res.items, [])
        self.assertEqual(rule_res.income_sources, {"salary": 100000.0, "freelance": 50000.0})

        class PartialPackageLLM:
            def extract(self, *args, **kwargs):
                return NLUResult(
                    intent="provide_income",
                    income_amount=100000.0,
                    income_operation="set",
                    items=[],
                    source="llm",
                )

        class SummedPackageLLM:
            def extract(self, *args, **kwargs):
                return NLUResult(
                    intent="provide_income",
                    income_amount=150000.0,
                    income_operation="set",
                    items=[],
                    source="llm",
                )

        cfg = get_config()
        for mode_cfg, llm in (
            (type(cfg)(**{**cfg.__dict__, "nlu_mode": "hybrid"}), PartialPackageLLM()),
            (type(cfg)(**{**cfg.__dict__, "nlu_mode": "llm"}), SummedPackageLLM()),
        ):
            extractor = NLUExtractor(config=mode_cfg, llm_extractor=llm)
            res = extractor.extract(prep.normalized_text)
            self.assertEqual(res.intent, "provide_income")
            self.assertEqual(res.income_amount, 150000.0)
            self.assertEqual(res.income_operation, "set")
            if mode_cfg.nlu_mode == "hybrid":
                self.assertEqual(
                    res.income_sources,
                    {"salary": 100000.0, "freelance": 50000.0},
                )


if __name__ == "__main__":
    unittest.main()
