"""Member 2: Unified NLU facade routing between local Ollama, Prayogshala Transformers, and rules."""

from __future__ import annotations

import importlib.util
from itertools import combinations
import json
import logging
import re
import time
import urllib.error
import urllib.request
from typing import Any, Optional

from nlu.llm_extractor import LLMNLUExtractor, OllamaNLUExtractor
from nlu.rule_extractor import RuleNLUExtractor, _income_source_for_clause, _split_clauses
from nlu.taxonomy import CategoryTaxonomy
from shared.config import AppConfig, get_config
from shared.schemas import NLUResult

logger = logging.getLogger(__name__)
_NUMBER_TOKEN_RE = re.compile(r"(?<![a-zA-Z0-9.])(\d+(?:\.\d+)?)")
_DAILY_FREQUENCY_RE = re.compile(
    r"\b(?:(?P<count>\d+(?:\.\d+)?(?=\s*times?\b)|once|twice|thrice|one|two|three|four)\s*"
    r"(?:times?\s*)?(?:a|per|each)\s+day|daily|every\s+day|per\s+day)\b",
    re.IGNORECASE,
)
_WEEKLY_FREQUENCY_RE = re.compile(
    r"\b(?:(?P<count>\d+(?:\.\d+)?(?=\s*times?\b)|once|twice|thrice|one|two|three|four)\s*"
    r"(?:times?\s*)?(?:a|per|each)\s+week|weekly|every\s+week|per\s+week)\b",
    re.IGNORECASE,
)
_FREQUENCY_COUNTS = {
    "once": 1.0,
    "one": 1.0,
    "twice": 2.0,
    "two": 2.0,
    "thrice": 3.0,
    "three": 3.0,
    "four": 4.0,
}
_COMMAND_INTENTS = frozenset(
    {
        "reset",
        "undo",
        "help",
        "ask_summary",
        "ask_missing",
        "list_categories",
        "load_sample",
    }
)


def _number_appears_in_text(value: float, text_numbers: list[float]) -> bool:
    return any(abs(value - candidate) <= 1e-6 for candidate in text_numbers)


def _income_appears_grounded(value: float, text_numbers: list[float]) -> bool:
    """Allow direct numeric matches or deterministic sums of multiple income components."""
    if _number_appears_in_text(value, text_numbers):
        return True
    if len(text_numbers) > 10:
        return False
    for r in range(2, min(4, len(text_numbers)) + 1):
        for comb in combinations(text_numbers, r):
            if abs(sum(comb) - value) <= 1e-2:
                return True
    return False


def _has_cuda_transformers() -> bool:
    if importlib.util.find_spec("transformers") is None:
        return False
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


class NLUExtractor:
    """Dispatches extraction to Ollama/Transformers LLM and/or deterministic rule parser."""

    def __init__(
        self,
        config: AppConfig | None = None,
        taxonomy: CategoryTaxonomy | None = None,
        llm_extractor: Any | None = None,
        rule_extractor: RuleNLUExtractor | None = None,
    ) -> None:
        self.config = config or get_config()
        self.taxonomy = taxonomy or CategoryTaxonomy(self.config.taxonomy_path)
        self.rule_extractor = rule_extractor or RuleNLUExtractor(self.taxonomy)
        self.active_backend = self._resolve_backend()
        if llm_extractor is not None:
            self.llm_extractor = llm_extractor
        elif self.active_backend == "ollama":
            self.llm_extractor = OllamaNLUExtractor(
                config=self.config, taxonomy=self.taxonomy
            )
        else:
            self.llm_extractor = LLMNLUExtractor(
                config=self.config, taxonomy=self.taxonomy
            )

    def _resolve_backend(self) -> str:
        backend = self.config.llm_backend
        if backend in {"ollama", "transformers"}:
            return backend
        return "transformers" if _has_cuda_transformers() else "ollama"

    @staticmethod
    def _normalize_recurring_amounts(result: NLUResult, text: str) -> NLUResult:
        """Convert explicitly recurring daily/weekly amounts to monthly estimates."""

        def _frequency(text_part: str) -> float | None:
            daily_matches = list(_DAILY_FREQUENCY_RE.finditer(text_part))
            weekly_matches = list(_WEEKLY_FREQUENCY_RE.finditer(text_part))
            matches = [(m, "daily") for m in daily_matches] + [
                (m, "weekly") for m in weekly_matches
            ]
            if not matches:
                return None
            match, period = max(matches, key=lambda pair: pair[0].start())
            count_text = match.group("count")
            if count_text:
                occurrences = _FREQUENCY_COUNTS.get(count_text.lower())
                if occurrences is None:
                    occurrences = float(count_text)
            else:
                occurrences = 1.0
            if period == "daily":
                multiplier = occurrences * 30.0
            else:
                multiplier = occurrences * 4.0
            return multiplier

        global_frequency = _frequency(text)
        if not global_frequency:
            return result
        global_multiplier = global_frequency
        changed = False
        for item in result.items:
            if item.amount is not None and not item.is_percentage and item.operation != "remove":
                item.amount = round(item.amount * global_multiplier, 2)
                changed = True

        if result.income_sources:
            source_clauses = _split_clauses(text)
            scaled_sources: dict[str, float] = {}
            for source, amount in result.income_sources.items():
                matching_clauses = [
                    clause
                    for clause in source_clauses
                    if _income_source_for_clause(clause.lower()) == source
                ]
                source_frequency = next(
                    (
                        frequency
                        for clause in reversed(matching_clauses)
                        if (frequency := _frequency(clause)) is not None
                    ),
                    None,
                )
                if (
                    source_frequency is None
                    and not matching_clauses
                    and len(result.income_sources) == 1
                ):
                    source_frequency = global_frequency
                source_multiplier = source_frequency if source_frequency is not None else 1.0
                scaled_sources[source] = round(amount * source_multiplier, 2)
                changed = changed or source_multiplier != 1.0
            result.income_sources = scaled_sources
            result.income_amount = round(sum(scaled_sources.values()), 2)
        elif result.income_amount is not None:
            result.income_amount = round(result.income_amount * global_multiplier, 2)
            changed = True

        if changed:
            result.frequency_note = (
                "Converted recurring daily/weekly amounts to monthly estimates "
                "(30 days per month; 4 weeks per month)."
            )
        return result

    def verify_llm_ready(self, timeout_sec: float = 3.0) -> tuple[bool, str]:
        """Ensure hybrid/llm mode is configured and the active LLM backend is reachable."""
        if self.config.nlu_mode not in {"hybrid", "llm"}:
            return (
                False,
                f"NLU_MODE='{self.config.nlu_mode}' is disabled for app runtime. "
                "Set NLU_MODE=hybrid (or llm) in .env — see RUNBOOK.md.",
            )

        if self.active_backend == "ollama":
            tags_url = f"{self.config.ollama_url}/api/tags"
            try:
                with urllib.request.urlopen(tags_url, timeout=timeout_sec) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
            except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
                return (
                    False,
                    f"Ollama server is not reachable at {self.config.ollama_url} ({exc}). "
                    "Start it first with 'ollama serve' (see RUNBOOK.md).",
                )

            installed = [
                str(m.get("name") or m.get("model") or "").strip()
                for m in payload.get("models", [])
            ]
            target = self.config.ollama_model
            expected = {target} if ":" in target else {target, f"{target}:latest"}
            if not any(name in expected for name in installed):
                avail = ", ".join(installed) if installed else "none"
                return (
                    False,
                    f"Ollama model '{target}' is not pulled locally (installed: {avail}). "
                    f"Run 'ollama pull {target}' first (see RUNBOOK.md).",
                )
            return True, f"Ready: {self.config.nlu_mode} (ollama:{target})"

        if (
            importlib.util.find_spec("transformers") is None
            or importlib.util.find_spec("torch") is None
        ):
            return (
                False,
                "Transformers backend is selected, but 'torch'/'transformers' are not installed. "
                "See RUNBOOK.md for BITS Prayogshala GPU setup or set LLM_BACKEND=ollama.",
            )
        if self.config.device.lower().startswith("cuda"):
            import torch

            if not torch.cuda.is_available():
                return (
                    False,
                    "CUDA device was requested for Transformers, but no CUDA GPU is available.",
                )
        return True, f"Ready: {self.config.nlu_mode} (transformers:{self.config.model_id})"

    def extract(
        self,
        normalized_text: str,
        last_asked_category: Optional[str] = None,
        last_referenced_category: Optional[str] = None,
        pending_clarification: Optional[dict[str, Any]] = None,
        custom_keywords: Optional[dict[str, str]] = None,
        recent_turns: Optional[list[dict[str, str]]] = None,
    ) -> NLUResult:
        """Extract intent and entities according to configured NLU_MODE and LLM_BACKEND."""
        t0 = time.perf_counter()
        mode = self.config.nlu_mode

        if mode in {"llm", "hybrid"}:
            try:
                kwargs: dict[str, Any] = {
                    "last_asked_category": last_asked_category,
                    "last_referenced_category": last_referenced_category,
                    "pending_clarification": pending_clarification,
                    "custom_keywords": custom_keywords,
                }
                if recent_turns is not None:
                    kwargs["recent_turns"] = recent_turns
                result = self.llm_extractor.extract(normalized_text, **kwargs)
                result = self._verify_number_grounding(result, normalized_text)
                if mode == "hybrid":
                    result = self._merge_rule_safety_net(
                        result,
                        normalized_text,
                        last_asked_category=last_asked_category,
                        last_referenced_category=last_referenced_category,
                        pending_clarification=pending_clarification,
                        custom_keywords=custom_keywords,
                    )
                    result = self._verify_number_grounding(result, normalized_text)
                elif pending_clarification:
                    has_num = bool(_NUMBER_TOKEN_RE.search(normalized_text))
                    if (
                        has_num
                        and result.intent == "clarify_category"
                        and not any(i.amount is not None for i in result.items)
                    ):
                        # New message supplied a numeric amount instead of a category name; don't trap it in clarification.
                        fallback = self.rule_extractor.extract(
                            normalized_text,
                            last_asked_category=last_asked_category,
                            last_referenced_category=last_referenced_category,
                            pending_clarification=pending_clarification,
                            custom_keywords=custom_keywords,
                        )
                        if fallback.intent != "unknown":
                            fallback.source = "rule_fallback"
                            fallback.latency_ms = (time.perf_counter() - t0) * 1000.0
                            return self._normalize_recurring_amounts(fallback, normalized_text)
                    elif (
                        not has_num
                        and result.intent not in _COMMAND_INTENTS
                        and (result.intent != "clarify_category" or not any(i.category for i in result.items))
                    ):
                        # Category reply while clarification is pending (e.g. 'dining_entertainment' or 'skip').
                        fallback = self.rule_extractor.extract(
                            normalized_text,
                            last_asked_category=last_asked_category,
                            last_referenced_category=last_referenced_category,
                            pending_clarification=pending_clarification,
                            custom_keywords=custom_keywords,
                        )
                        if fallback.intent == "clarify_category":
                            fallback.source = "rule_fallback"
                            fallback.latency_ms = (time.perf_counter() - t0) * 1000.0
                            return self._normalize_recurring_amounts(fallback, normalized_text)
                result.latency_ms = (time.perf_counter() - t0) * 1000.0
                return self._normalize_recurring_amounts(result, normalized_text)
            except Exception as exc:
                logger.info("Using rule fallback after LLM error: %s", exc)
                fallback = self.rule_extractor.extract(
                    normalized_text,
                    last_asked_category=last_asked_category,
                    last_referenced_category=last_referenced_category,
                    pending_clarification=pending_clarification,
                    custom_keywords=custom_keywords,
                )
                fallback.source = "rule_fallback"
                fallback.error_reason = str(exc)
                fallback.latency_ms = (time.perf_counter() - t0) * 1000.0
                return self._normalize_recurring_amounts(fallback, normalized_text)

        result = self.rule_extractor.extract(
            normalized_text,
            last_asked_category=last_asked_category,
            last_referenced_category=last_referenced_category,
            pending_clarification=pending_clarification,
            custom_keywords=custom_keywords,
        )
        result.latency_ms = (time.perf_counter() - t0) * 1000.0
        return self._normalize_recurring_amounts(result, normalized_text)

    def _merge_rule_safety_net(
        self,
        llm_result: NLUResult,
        normalized_text: str,
        *,
        last_asked_category: Optional[str],
        last_referenced_category: Optional[str],
        pending_clarification: Optional[dict[str, Any]],
        custom_keywords: Optional[dict[str, str]],
    ) -> NLUResult:
        """Backfill explicit income or named expense items if the LLM dropped them."""
        rule_result = self.rule_extractor.extract(
            normalized_text,
            last_asked_category=last_asked_category,
            last_referenced_category=last_referenced_category,
            pending_clarification=pending_clarification,
            custom_keywords=custom_keywords,
        )
        if (
            pending_clarification
            and llm_result.intent == "clarify_category"
            and rule_result.intent in {"provide_income", "add_expense", "revise_amount", "remove_expense"}
            and _NUMBER_TOKEN_RE.search(normalized_text)
        ):
            rule_result.source = llm_result.source
            return rule_result

        if (
            pending_clarification
            and rule_result.intent == "clarify_category"
            and llm_result.intent not in _COMMAND_INTENTS
        ):
            rule_result.source = llm_result.source
            return rule_result

        if (
            last_asked_category
            and rule_result.income_amount is None
            and len(rule_result.items) == 1
            and rule_result.items[0].category is None
            and not rule_result.items[0].needs_clarification
            and llm_result.intent not in _COMMAND_INTENTS
        ):
            rule_result.source = llm_result.source
            return rule_result

        if llm_result.intent in {"reset", "undo"} and rule_result.intent not in {"reset", "undo"}:
            # Destructive actions must be present in the current user turn. Do not
            # let the LLM replay a reset/undo mentioned in recent conversation context.
            rule_result.source = llm_result.source
            return rule_result

        if rule_result.income_sources:
            # The deterministic parser identifies source names and grounds each
            # amount to the user's text; use it to normalize LLM output.
            llm_result.income_sources = dict(rule_result.income_sources)
            llm_result.income_amount = rule_result.income_amount
            llm_result.income_operation = rule_result.income_operation
            income_values = set(rule_result.income_sources.values())
            if rule_result.income_amount is not None:
                income_values.add(rule_result.income_amount)
            llm_result.items = [
                item
                for item in llm_result.items
                if not (
                    (item.category is None and item.amount in income_values)
                    or (
                        item.category == "savings"
                        and item.amount == rule_result.income_sources.get("stocks")
                    )
                )
            ]

            rental_income = rule_result.income_sources.get("rental")
            rule_housing_amounts = {
                item.amount
                for item in rule_result.items
                if item.category == "housing" and item.amount is not None
            }
            if rental_income is not None and rule_housing_amounts:
                # Rent received from another property is income, not another
                # housing expense. Keep any separately parsed rent payment.
                llm_result.items = [
                    item
                    for item in llm_result.items
                    if not (
                        item.category == "housing"
                        and item.amount == rental_income
                        and item.amount not in rule_housing_amounts
                    )
                ]

        if llm_result.income_amount is not None and rule_result.income_amount is None:
            if last_asked_category or rule_result.items:
                llm_result.income_amount = None
                llm_result.income_sources = {}

        if rule_result.income_amount is not None:
            if llm_result.income_amount is None:
                llm_result.income_amount = rule_result.income_amount
                llm_result.income_operation = rule_result.income_operation
                llm_result.items = [
                    item
                    for item in llm_result.items
                    if not (item.category is None and item.amount == rule_result.income_amount)
                ]
            elif abs(rule_result.income_amount - llm_result.income_amount) > 1e-2:
                text_nums = [float(m) for m in _NUMBER_TOKEN_RE.findall(normalized_text)]
                if (
                    not _number_appears_in_text(rule_result.income_amount, text_nums)
                    and _income_appears_grounded(rule_result.income_amount, text_nums)
                ):
                    llm_result.income_amount = rule_result.income_amount
                    llm_result.income_operation = rule_result.income_operation
                    rule_unknown_amts = {r.amount for r in rule_result.items if r.category is None}
                    llm_result.items = [
                        item
                        for item in llm_result.items
                        if not (
                            item.category is None
                            and item.amount is not None
                            and item.amount not in rule_unknown_amts
                            and _number_appears_in_text(item.amount, text_nums)
                        )
                    ]

        text_matched_cats = {
            cat
            for cat, _, _, _ in self.taxonomy.find_all_categories(
                normalized_text, custom_keywords=custom_keywords
            )
        }
        existing_cats = {item.category for item in llm_result.items if item.category}
        for r_item in rule_result.items:
            if r_item.category and r_item.category not in existing_cats:
                # Drop ungrounded LLM category guesses on the same amount (e.g., 'savings' for 'driver salary')
                llm_result.items = [
                    l_item
                    for l_item in llm_result.items
                    if not (
                        l_item.amount == r_item.amount
                        and l_item.category not in text_matched_cats
                    )
                ]
                llm_result.items.append(r_item)
                existing_cats.add(r_item.category)
            elif r_item.category and r_item.category in existing_cats:
                for l_item in llm_result.items:
                    if l_item.category == r_item.category and l_item.amount == r_item.amount:
                        if l_item.operation == "subtract" and r_item.operation != "subtract":
                            l_item.operation = r_item.operation
                        elif r_item.operation == "set" and l_item.operation == "add":
                            l_item.operation = "set"

        if (
            len(llm_result.items) == 1
            and len(rule_result.items) == 1
            and rule_result.items[0].needs_clarification
            and llm_result.items[0].category in {None, "other"}
        ):
            llm_result.items[0].category = None
            llm_result.items[0].needs_clarification = True
            llm_result.items[0].unknown_label = rule_result.items[0].unknown_label
            if llm_result.items[0].operation == "subtract" and rule_result.items[0].operation != "subtract":
                llm_result.items[0].operation = rule_result.items[0].operation
        elif (
            rule_result.items
            and any(r.needs_clarification for r in rule_result.items)
            and any(l.category not in text_matched_cats for l in llm_result.items)
        ):
            for r_item in rule_result.items:
                if r_item.needs_clarification:
                    llm_result.items = [
                        l_item
                        for l_item in llm_result.items
                        if not (
                            l_item.amount == r_item.amount
                            and l_item.category not in text_matched_cats
                        )
                    ]
                    llm_result.items.append(r_item)

        if not any(r.operation == "subtract" for r in rule_result.items):
            for l_item in llm_result.items:
                if l_item.operation == "subtract":
                    matched = next(
                        (
                            r
                            for r in rule_result.items
                            if r.amount == l_item.amount
                            and (r.category == l_item.category or r.needs_clarification)
                        ),
                        None,
                    )
                    l_item.operation = matched.operation if matched else "add"

        if not llm_result.items and rule_result.items and llm_result.intent in {
            "greet",
            "provide_income",
            "add_expense",
            "revise_amount",
            "remove_expense",
            "clarify_category",
        }:
            llm_result.items = rule_result.items
            if llm_result.intent in {"greet", "provide_income"} and llm_result.income_amount is None:
                llm_result.intent = rule_result.intent

        if llm_result.intent == "help" and rule_result.intent == "list_categories":
            llm_result.intent = "list_categories"

        if llm_result.intent in {"unknown", "greet"} and rule_result.intent != "unknown":
            if llm_result.intent == "unknown" or rule_result.income_amount is not None or rule_result.items or llm_result.items:
                llm_result.intent = rule_result.intent
                if not llm_result.items and rule_result.items:
                    llm_result.items = rule_result.items
                if llm_result.profile_name is None:
                    llm_result.profile_name = rule_result.profile_name
        elif llm_result.intent == "provide_income" and llm_result.items:
            llm_result.intent = "add_expense"
        elif (
            llm_result.intent == "add_expense"
            and llm_result.income_amount is not None
            and not llm_result.items
        ):
            llm_result.intent = rule_result.intent
            if rule_result.income_operation != "set":
                llm_result.income_operation = rule_result.income_operation

        if llm_result.intent in {
            "unknown",
            "greet",
            "ask_summary",
            "ask_missing",
            "list_categories",
            "load_sample",
            "undo",
            "reset",
            "help",
        }:
            llm_result.items = []
            llm_result.income_amount = None
            llm_result.income_sources = {}

        if llm_result.intent != "load_sample":
            llm_result.profile_name = None
        return llm_result

    def _verify_number_grounding(
        self, result: NLUResult, normalized_text: str
    ) -> NLUResult:
        """Strip any hallucinated numbers from LLM output that do not appear in input text."""
        text_numbers = [float(m) for m in _NUMBER_TOKEN_RE.findall(normalized_text)]

        if result.income_amount is not None and not _income_appears_grounded(
            result.income_amount, text_numbers
        ):
            logger.warning(
                "Dropped ungrounded income_amount=%s not present in %r",
                result.income_amount,
                normalized_text,
            )
            result.income_amount = None

        result.income_sources = {
            source: amount
            for source, amount in result.income_sources.items()
            if _income_appears_grounded(amount, text_numbers)
        }

        grounded_items = []
        for item in result.items:
            if item.amount is not None and not _number_appears_in_text(
                item.amount, text_numbers
            ):
                if result.intent == "clarify_category" and item.category:
                    # Clarification replies name only a category; clear echoed pending amounts instead of dropping the category.
                    item.amount = None
                    item.is_percentage = False
                    grounded_items.append(item)
                    continue
                logger.warning(
                    "Dropped ungrounded item amount=%s (category=%s) not present in %r",
                    item.amount,
                    item.category,
                    normalized_text,
                )
                continue
            grounded_items.append(item)
        result.items = grounded_items
        return result
