"""Member 2: Open-source LLM NLU extractors (local Ollama + Prayogshala Hugging Face)."""

from __future__ import annotations

import json
import logging
import re
import urllib.error
import urllib.request
from typing import Any, Optional

from nlu.taxonomy import CategoryTaxonomy
from shared.config import AppConfig, get_config
from shared.schemas import ExtractedItem, NLUResult

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """You are an NLU JSON parser for a Personal Budget Assistant.
Extract the user's intent and structured budget fields into STRICT JSON ONLY (no markdown, no explanation).

Allowed intents:
- greet
- provide_income
- add_expense
- revise_amount
- remove_expense
- clarify_category
- ask_summary
- ask_missing
- list_categories
- load_sample
- undo
- reset
- help
- unknown

Canonical categories:
housing, utilities, groceries, transport, domestic_help, healthcare, insurance, debt_emi, education, taxes, dining_entertainment, shopping, personal_care, travel_vacation, family_gifts, savings, other

Allowed operations: "set", "add", "subtract", "remove"

Return JSON with this exact schema:
{
  "intent": "<one allowed intent>",
  "income_amount": <number or null>,
  "income_operation": "set" | "add" | "subtract",
    "income_sources": {"salary": <monthly amount>, "freelance": <monthly amount>},
  "items": [
    {"category": "<canonical category or custom or null>", "amount": <number or null>, "operation": "set"|"add"|"subtract"|"remove", "is_percentage": <boolean>, "needs_clarification": <boolean>, "unknown_label": <string or null>}
  ],
  "profile_name": <string or null>,
  "confidence": <float between 0.0 and 1.0>
}
Rules:
1. Never invent numbers not present in the user message.
2. If the user only provides a bare number or says "make it X" without naming a category, set "category": null.
3. For explicit replacement/update ("change rent to 20k", "set groceries to 6k", "rent is 18k", "from 15k to 18k"), use operation "set".
4. For incremental spending or additions ("add 500 to groceries", "spent 300 on lunch", "20Rs fuel", "paid 400 for cab", "pay 18000 for rent"), use operation "add" (NEVER "subtract" for "pay"/"paid"/"spent").
5. For reductions or refunds ("subtract 200 from transport", "reduce dining by 1000", "refund 300 on shopping"), use operation "subtract".
6. If the user expresses an expense as a percentage of income (e.g., "15% of my income is rent"), set "amount": 15 and "is_percentage": true with operation "set".
7. If the user mentions an expense item that does not map to any known category or custom keyword, set "category": null, "needs_clarification": true, and "unknown_label" to the core item/noun phrase without spend verbs like eat/ate/bought/ordered/spent (e.g., "pet supplies" or "icecream", not "icecream eat").
8. When a message contains BOTH income and expenses (e.g., "My salary is 65000, rent 18000"), populate BOTH "income_amount" AND "items" (with intent "add_expense"). Record each distinct monthly income stream in "income_sources" using keys such as salary, freelance, stocks, rental, business, bonus, stipend, pension, or interest. "income_amount" must equal the sum of those sources. For example, salary 60000 + stocks 10000 + freelance 20000 means income_sources={"salary":60000,"stocks":10000,"freelance":20000} and income_amount=90000. Rent RECEIVED from a second house/property is "rental" income; rent PAID for the user's home is a housing expense. When both are mentioned, record both separately (e.g., "I get 30k rent from another house and pay 20k rent" => rental income 30000 and housing expense 20000). Do not classify stock/dividend returns as savings contributions.
9. When Context pending_clarification is NOT null and the user replies with a category name or 'skip'/'cancel' without numbers, return intent "clarify_category" with items=[{"category": "<category>", "amount": null, "operation": "set", "needs_clarification": false}]. If the user message includes a new numeric amount (e.g., "ice cream eat 750"), classify it as add_expense/revise_amount with that number instead of clarify_category.
10. NEVER set "income_amount" unless the message explicitly sets or updates the user's own salary/income (NOT "X% of my salary/income", which is a percentage expense). If Context last_asked_category is NOT null and the user gives a bare, approximate, or percentage reply (e.g., "10000", "something around 10000", or "10% of my salary"), return intent "add_expense" with items=[{"category": null, "amount": <number>, "operation": "set", "is_percentage": <true if % else false>, "needs_clarification": false}].
11. If a greeting also includes income or expenses (e.g., "Hi my name is ... and monthly salary is 100000"), use intent "provide_income" or "add_expense" (NOT "greet") and NEVER put a person's name into "profile_name".
12. Payments to staff/helpers like "driver salary", "maid salary", or "cook salary" belong to expense category "domestic_help" (NEVER "income_amount" and NEVER "savings"). Only use "savings" when the user explicitly mentions saving/investing (savings, SIP, FD, mutual fund, emergency fund).
13. If the user asks to reset or start a new month's expenses (e.g., "reset for new month", "start fresh month"), use intent "reset".
14. Classify ONLY the current user message. Recent conversation is context only; never repeat or re-execute a command from a prior turn. In particular, if the current message is "Hi" after a previous reset, use intent "greet", not "reset".

Few-shot examples:
User message: "Hi my name is Vinay and monthly salary is 100000"
Output: {"intent": "provide_income", "income_amount": 100000, "income_operation": "set", "items": [], "profile_name": null, "confidence": 0.98}

Context: last_asked_category=housing | User message: "something around 10000"
Output: {"intent": "add_expense", "income_amount": null, "income_operation": "set", "items": [{"category": null, "amount": 10000, "operation": "set", "is_percentage": false, "needs_clarification": false, "unknown_label": null}], "profile_name": null, "confidence": 0.95}

User message: "5000 fuel and 10000 driver salary"
Output: {"intent": "add_expense", "income_amount": null, "income_operation": "set", "items": [{"category": "transport", "amount": 5000, "operation": "add", "is_percentage": false, "needs_clarification": false, "unknown_label": null}, {"category": "domestic_help", "amount": 10000, "operation": "add", "is_percentage": false, "needs_clarification": false, "unknown_label": null}], "profile_name": null, "confidence": 0.96}

User message: "reduce groceries by 1000 and change rent from 15000 to 18000"
Output: {"intent": "revise_amount", "income_amount": null, "income_operation": "set", "items": [{"category": "groceries", "amount": 1000, "operation": "subtract", "is_percentage": false, "needs_clarification": false, "unknown_label": null}, {"category": "housing", "amount": 18000, "operation": "set", "is_percentage": false, "needs_clarification": false, "unknown_label": null}], "profile_name": null, "confidence": 0.96}

User message: "15% of my total income is being used as House Rent"
Output: {"intent": "add_expense", "income_amount": null, "income_operation": "set", "items": [{"category": "housing", "amount": 15, "operation": "set", "is_percentage": true, "needs_clarification": false, "unknown_label": null}], "profile_name": null, "confidence": 0.95}

User message: "spent 1200 on pet supplies"
Output: {"intent": "add_expense", "income_amount": null, "income_operation": "set", "items": [{"category": null, "amount": 1200, "operation": "add", "is_percentage": false, "needs_clarification": true, "unknown_label": "pet supplies"}], "profile_name": null, "confidence": 0.9}
"""

_OLLAMA_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "intent": {
            "type": "string",
            "enum": [
                "greet",
                "provide_income",
                "add_expense",
                "revise_amount",
                "remove_expense",
                "clarify_category",
                "ask_summary",
                "ask_missing",
                "list_categories",
                "load_sample",
                "undo",
                "reset",
                "help",
                "unknown",
            ],
        },
        "income_amount": {"type": ["number", "null"]},
        "income_sources": {
            "type": "object",
            "additionalProperties": {"type": "number"},
        },
        "income_operation": {
            "type": "string",
            "enum": ["set", "add", "subtract"],
        },
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "category": {"type": ["string", "null"]},
                    "amount": {"type": ["number", "null"]},
                    "operation": {
                        "type": "string",
                        "enum": ["set", "add", "subtract", "remove"],
                    },
                    "is_percentage": {"type": "boolean"},
                    "needs_clarification": {"type": "boolean"},
                    "unknown_label": {"type": ["string", "null"]},
                },
                "required": [
                    "category",
                    "amount",
                    "operation",
                    "is_percentage",
                    "needs_clarification",
                    "unknown_label",
                ],
            },
        },
        "profile_name": {"type": ["string", "null"]},
        "confidence": {"type": "number"},
    },
    "required": [
        "intent",
        "income_amount",
        "income_sources",
        "income_operation",
        "items",
        "profile_name",
        "confidence",
    ],
}


def parse_llm_json_payload(
    raw_output: str,
    taxonomy: CategoryTaxonomy,
    custom_keywords: dict[str, str] | None = None,
) -> NLUResult:
    """Parse and validate raw LLM text into an NLUResult."""
    cleaned = raw_output.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(0)

    data: dict[str, Any] = json.loads(cleaned)

    valid_intents = {
        "greet",
        "provide_income",
        "add_expense",
        "revise_amount",
        "remove_expense",
        "clarify_category",
        "ask_summary",
        "ask_missing",
        "list_categories",
        "load_sample",
        "undo",
        "reset",
        "help",
        "unknown",
    }
    intent = str(data.get("intent", "unknown")).strip()
    if intent not in valid_intents:
        intent = "unknown"

    income_amt = data.get("income_amount")
    income_val = float(income_amt) if income_amt is not None else None
    raw_sources = data.get("income_sources")
    income_sources: dict[str, float] = {}
    if isinstance(raw_sources, dict):
        for raw_source, raw_amount in raw_sources.items():
            source = re.sub(r"[^a-z0-9_]+", "_", str(raw_source).strip().lower()).strip("_")
            if source and raw_amount is not None:
                try:
                    income_sources[source[:40]] = float(raw_amount)
                except (TypeError, ValueError):
                    continue
    income_op = str(data.get("income_operation", "set"))
    if income_op not in {"set", "add", "subtract", "remove"}:
        income_op = "set"

    parsed_items: list[ExtractedItem] = []
    for entry in data.get("items") or []:
        raw_cat = entry.get("category")
        canonical = (
            taxonomy.normalize_category(raw_cat, custom_keywords=custom_keywords)
            if raw_cat
            else None
        )
        if raw_cat and canonical is None and intent == "clarify_category":
            canonical = str(raw_cat).strip().lower().replace(" ", "_")
        raw_amt = entry.get("amount")
        amt_val = float(raw_amt) if raw_amt is not None else None
        op = str(entry.get("operation", "set"))
        if op not in {"set", "add", "subtract", "remove"}:
            op = "set"
        needs_clar = bool(entry.get("needs_clarification", False))
        unknown_label = entry.get("unknown_label")
        if raw_cat and canonical is None and intent != "clarify_category":
            needs_clar = True
            if not unknown_label:
                unknown_label = str(raw_cat).strip()
        if needs_clar:
            canonical = None
        parsed_items.append(
            ExtractedItem(
                category=canonical,
                amount=amt_val,
                operation=op,
                is_percentage=bool(entry.get("is_percentage", False)),
                needs_clarification=needs_clar,
                unknown_label=unknown_label,
            )
        )

    confidence = float(data.get("confidence", 0.85))
    return NLUResult(
        intent=intent,  # type: ignore[arg-type]
        income_amount=income_val,
        income_operation=income_op,  # type: ignore[arg-type]
        items=parsed_items,
        income_sources=income_sources,
        profile_name=data.get("profile_name"),
        confidence=max(0.0, min(1.0, confidence)),
        source="llm",
    )


def _format_user_prompt(
    normalized_text: str,
    last_asked_category: Optional[str],
    last_referenced_category: Optional[str],
    pending_clarification: Optional[dict[str, Any]],
    custom_keywords: Optional[dict[str, str]],
    recent_turns: Optional[list[dict[str, str]]] = None,
) -> str:
    history_lines: list[str] = []
    if recent_turns:
        for turn in recent_turns[-4:]:
            role = turn.get("role", "user")
            snippet = str(turn.get("text", "")).replace("\n", " ")[:180]
            history_lines.append(f"{role}: {snippet}")
    history_block = (
        "Recent conversation:\n" + "\n".join(history_lines) + "\n"
        if history_lines
        else ""
    )
    context_note = (
        f"Context: last_asked_category={last_asked_category}, "
        f"last_referenced_category={last_referenced_category}, "
        f"pending_clarification={pending_clarification}, "
        f"custom_keywords={custom_keywords}."
    )
    return f"{history_block}{context_note}\nUser message: {normalized_text}"


class OllamaNLUExtractor:
    """Local LLM NLU extractor talking to a running Ollama HTTP server (/api/chat)."""

    def __init__(
        self,
        config: AppConfig | None = None,
        taxonomy: CategoryTaxonomy | None = None,
        timeout_seconds: float | None = None,
    ) -> None:
        self.config = config or get_config()
        self.taxonomy = taxonomy or CategoryTaxonomy(self.config.taxonomy_path)
        self.timeout_seconds = (
            timeout_seconds
            if timeout_seconds is not None
            else self.config.ollama_timeout
        )

    def extract(
        self,
        normalized_text: str,
        last_asked_category: Optional[str] = None,
        last_referenced_category: Optional[str] = None,
        pending_clarification: Optional[dict[str, Any]] = None,
        custom_keywords: Optional[dict[str, str]] = None,
        recent_turns: Optional[list[dict[str, str]]] = None,
    ) -> NLUResult:
        """Send prompt to local Ollama /api/chat with JSON schema enforcement."""
        user_prompt = _format_user_prompt(
            normalized_text,
            last_asked_category,
            last_referenced_category,
            pending_clarification,
            custom_keywords,
            recent_turns=recent_turns,
        )
        payload = {
            "model": self.config.ollama_model,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "format": _OLLAMA_JSON_SCHEMA,
            "stream": False,
            "keep_alive": "30m",
            "options": {
                "temperature": self.config.llm_temperature,
                "num_predict": self.config.llm_max_new_tokens,
            },
        }
        req = urllib.request.Request(
            url=f"{self.config.ollama_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Ollama server unreachable at {self.config.ollama_url}: {exc}"
            ) from exc

        raw_output = str(body.get("message", {}).get("content", "")).strip()
        if not raw_output:
            raise RuntimeError("Ollama returned an empty response.")
        return parse_llm_json_payload(
            raw_output, self.taxonomy, custom_keywords=custom_keywords
        )


class LLMNLUExtractor:
    """Lazy-loading Hugging Face transformers NLU extractor for Qwen2.5-7B-Instruct."""

    def __init__(
        self,
        config: AppConfig | None = None,
        taxonomy: CategoryTaxonomy | None = None,
    ) -> None:
        self.config = config or get_config()
        self.taxonomy = taxonomy or CategoryTaxonomy(self.config.taxonomy_path)
        self._model = None
        self._tokenizer = None
        self._load_error: Optional[str] = None

    def _ensure_loaded(self) -> bool:
        if self._model is not None and self._tokenizer is not None:
            return True
        if self._load_error is not None:
            return False

        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            model_kwargs: dict[str, Any] = {"device_map": self.config.device}

            if self.config.load_in_4bit:
                from transformers import BitsAndBytesConfig

                model_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16,
                )
            else:
                dtype_map = {
                    "bfloat16": torch.bfloat16,
                    "float16": torch.float16,
                    "float32": torch.float32,
                }
                model_kwargs["torch_dtype"] = dtype_map.get(
                    self.config.torch_dtype.lower(), torch.bfloat16
                )

            self._tokenizer = AutoTokenizer.from_pretrained(self.config.model_id)
            self._model = AutoModelForCausalLM.from_pretrained(
                self.config.model_id, **model_kwargs
            )
            return True
        except Exception as exc:
            self._load_error = str(exc)
            logger.warning("LLM load failed (%s); falling back to rules.", exc)
            return False

    def extract(
        self,
        normalized_text: str,
        last_asked_category: Optional[str] = None,
        last_referenced_category: Optional[str] = None,
        pending_clarification: Optional[dict[str, Any]] = None,
        custom_keywords: Optional[dict[str, str]] = None,
        recent_turns: Optional[list[dict[str, str]]] = None,
    ) -> NLUResult:
        """Run Qwen2.5 inference and return validated NLUResult; raises on failure."""
        if not self._ensure_loaded():
            raise RuntimeError(self._load_error or "LLM model could not be loaded.")

        import torch

        user_prompt = _format_user_prompt(
            normalized_text,
            last_asked_category,
            last_referenced_category,
            pending_clarification,
            custom_keywords,
            recent_turns=recent_turns,
        )
        messages = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        prompt_text = self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._tokenizer([prompt_text], return_tensors="pt").to(
            self._model.device
        )

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": self.config.llm_max_new_tokens,
            "do_sample": self.config.llm_temperature > 0.0,
        }
        if self.config.llm_temperature > 0.0:
            gen_kwargs["temperature"] = self.config.llm_temperature

        with torch.no_grad():
            generated = self._model.generate(**inputs, **gen_kwargs)

        new_tokens = generated[0][inputs["input_ids"].shape[1] :]
        raw_output = self._tokenizer.decode(new_tokens, skip_special_tokens=True)
        return parse_llm_json_payload(
            raw_output, self.taxonomy, custom_keywords=custom_keywords
        )
