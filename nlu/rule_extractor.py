"""Member 2: Deterministic rule-based NLU extractor (used locally & as LLM fallback)."""

from __future__ import annotations

from difflib import SequenceMatcher
import re
from typing import Any, Optional

from nlu.taxonomy import _NOISE_ACTION_WORDS, CategoryTaxonomy
from shared.schemas import ExtractedItem, NLUResult, OperationType

_GREET_RE = re.compile(
    r"^(?:hi|hello|hey|namaste|good\s+(?:morning|afternoon|evening))[\s!.,?]*$",
    re.IGNORECASE,
)

_INCOME_KEYWORDS = (
    "salary",
    "income",
    "earn",
    "earning",
    "earnings",
    "i get",
    "i got",
    "i receive",
    "i received",
    "paycheck",
    "paycheque",
    "stipend",
    "revenue",
    "take home",
    "take-home",
    "monthly pay",
    "freelance",
    "freelancing",
    "side income",
    "ctc",
    "salary package",
    "pay package",
    "wage",
    "wages",
    "bonus",
)

_REVISION_KEYWORDS = (
    "change",
    "update",
    "revise",
    "modify",
    "correct",
    "actually",
    "instead",
    "make it",
    "set ",
    "replace",
    "bump",
    "adjust",
)

_ADD_OP_KEYWORDS = (
    "add ",
    "additionally ",
    "plus ",
    "extra ",
    "more ",
    "another ",
    "increase ",
    "on top",
    "spent ",
    "spend ",
    "paid ",
    "pay ",
    "bought ",
    "buy ",
    "ordered ",
    "order ",
    "gave ",
    "give ",
)
_SUBTRACT_OP_KEYWORDS = (
    "reduce ",
    "decrease ",
    "subtract ",
    "deduct ",
    "less ",
    "lower ",
    "cut ",
    "refund ",
    "cashback ",
    "got back ",
    "returned ",
)
_REMOVE_KEYWORDS = ("remove ", "delete ", "drop ", "clear ", "cancel ")

_SUMMARY_KEYWORDS = (
    "summary",
    "breakdown",
    "status",
    "report",
    "how much left",
    "balance",
    "overview",
    "show budget",
    "show my budget",
    "current budget",
    "my budget",
    "total",
)

_MISSING_KEYWORDS = (
    "missing",
    "what else",
    "left to add",
    "pending categories",
    "incomplete",
)

_LIST_CATEGORIES_KEYWORDS = (
    "what categories",
    "which categories",
    "list categories",
    "show categories",
    "more categories",
    "add more categories",
    "supported categories",
    "keywords",
    "keyword mapping",
    "categories",
)

_SAMPLE_KEYWORDS = ("sample", "demo profile", "load profile", "example profile", "preset")
_UNDO_KEYWORDS = ("undo", "revert", "go back", "previous state")
_RESET_KEYWORDS = (
    "reset",
    "start over",
    "clear all",
    "new budget",
    "new month",
    "next month budget",
    "fresh month",
    "fresh start",
)
_HELP_KEYWORDS = ("help", "how do i", "what can you do", "commands", "instructions")
_CANCEL_WORDS = {"cancel", "skip", "ignore", "never mind", "nevermind", "none", "no"}

_NUMBER_RE = re.compile(r"(?<![a-zA-Z0-9.])(\d+(?:\.\d+)?)")
_PERCENT_RE = re.compile(r"(?<![a-zA-Z0-9.])(\d+(?:\.\d+)?)\s*(?:%|percent\b)", re.IGNORECASE)
_PERCENT_OF_BASE_RE = re.compile(
    r"(?:%|percent)\s+(?:of\s+)?(?:(?:my|the|total|monthly|net|gross|annual)\s+)*(?:income|salary|earnings|paycheck|paycheque|pay|stipend|revenue|budget)\b",
    re.IGNORECASE,
)
_FROM_TO_RE = re.compile(
    r"\bfrom\s+\d+(?:\.\d+)?\s+to\s+(\d+(?:\.\d+)?)", re.IGNORECASE
)
_THIRD_PARTY_SALARY_RE = re.compile(
    r"(?:\b[a-z]+'s|\b(?:driver|maid|cook|helper|househelp|staff|guard|watchman|nanny|babysitter|cleaner|gardener|servant|tutor|teacher|coach|trainer|assistant|nurse|caretaker|worker|employee|contractor|intern))\s+(?:salary|salaries|wages?|pay|stipend|salry|salery)\b",
    re.IGNORECASE,
)

_SINGLE_INCOME_TERMS = (
    "salary",
    "income",
    "earnings",
    "paycheck",
    "paycheque",
    "stipend",
    "revenue",
    "freelance",
    "bonus",
    "wages",
)

_STOCK_SPEND_RE = re.compile(
    r"\b(?:buy|bought|purchase|purchased|invest|invested|investing|"
    r"allocate|allocated|add|put|sip)\b",
    re.IGNORECASE,
)


def _income_source_for_clause(clause_lower: str) -> Optional[str]:
    """Return the named income source in a clause, defaulting generic income to salary."""
    if re.search(r"\b(?:freelance|freelancing|freelancer|contracting)\b", clause_lower):
        return "freelance"
    if re.search(
        r"\b(?:stocks?|shares?|dividends?|capital\s+gains?|stock\s+returns?)\b",
        clause_lower,
    ):
        return "stocks"
    if re.search(r"\b(?:rental\s+income|rent\s+income|income\s+from\s+rent)\b", clause_lower):
        return "rental"
    if re.search(
        r"\b(?:get|got|receive|received|earn|earned|collect|collected)\b"
        r"[^,;&.]{0,80}\b(?:rent|rental)\b",
        clause_lower,
    ):
        return "rental"
    if re.search(r"\bbusiness\s+(?:income|earnings|revenue)\b|\bincome\s+from\s+business\b", clause_lower):
        return "business"
    if re.search(r"\bbonus(?:es)?\b", clause_lower):
        return "bonus"
    if re.search(r"\bstipend\b", clause_lower):
        return "stipend"
    if re.search(r"\bpension\b", clause_lower):
        return "pension"
    if re.search(r"\binterest\s+(?:income|earned|earnings)\b", clause_lower):
        return "interest"
    if (
        any(re.search(rf"\b{re.escape(k)}\b", clause_lower) for k in _INCOME_KEYWORDS)
        or re.search(r"\bmy\s+package\b", clause_lower)
        or _has_fuzzy_income_keyword(clause_lower, _STOPWORDS)
    ):
        return "salary"
    return None


def _has_fuzzy_income_keyword(clause_lower: str, skip_words: set[str]) -> bool:
    """Detect misspelled income terms (e.g., 'salry' -> 'salary')."""
    for token in re.findall(r"\b[a-z]{4,}\b", clause_lower):
        if token in skip_words:
            continue
        for term in _SINGLE_INCOME_TERMS:
            if abs(len(token) - len(term)) > 2:
                continue
            ratio = SequenceMatcher(None, token, term).ratio()
            if ratio >= 0.80 and (token[0] == term[0] or ratio >= 0.86):
                return True
    return False

_STOPWORDS = {
    "i", "me", "my", "we", "our", "you", "your", "it", "this", "that",
    "have", "has", "had", "am", "is", "are", "was", "were", "be", "being",
    "spent", "spend", "paid", "pay", "give", "gave", "put", "add", "added",
    "set", "change", "update", "revise", "make", "used", "using", "allocate",
    "allocated", "budget", "budgeted", "monthly", "per", "month", "total",
    "for", "on", "to", "towards", "under", "in", "into", "as", "of", "from",
    "by", "with", "at", "about", "around", "approx", "approximately", "roughly",
    "nearly", "almost", "something", "maybe", "probably", "like", "say",
    "only", "max", "min", "minimum", "maximum", "close", "think", "guess",
    "should", "would", "could", "might", "will", "each", "every",
    "yesterday", "today", "tomorrow", "extra", "more", "plus", "cost", "worth",
    "rupees", "rs", "inr", "the", "a", "an", "also", "then", "now", "please",
    "category", "new", "custom", "create", "map", "assign", "call",
}.union(_NOISE_ACTION_WORDS)


def _extract_clause_amount(clause: str) -> tuple[Optional[float], bool]:
    """Extract target amount and whether it is expressed as a percentage of income."""
    from_to = _FROM_TO_RE.search(clause)
    if from_to:
        return float(from_to.group(1)), False
    pct_matches = _PERCENT_RE.findall(clause)
    if pct_matches:
        return float(pct_matches[-1]), True
    numbers = _NUMBER_RE.findall(clause)
    if not numbers:
        return None, False
    return float(numbers[-1]), False


def _extract_unknown_label(clause: str) -> Optional[str]:
    """Extract a potential unrecognized category/item phrase from a numeric clause."""
    base = _PERCENT_OF_BASE_RE.sub(" ", clause)
    prep_match = re.search(
        r"\b(?:for|on|towards|under|as)\s+([a-zA-Z][a-zA-Z0-9\s_-]{1,35})",
        base,
        re.IGNORECASE,
    )
    candidate = prep_match.group(1) if prep_match else base
    cleaned = _PERCENT_RE.sub(" ", candidate)
    cleaned = _NUMBER_RE.sub(" ", cleaned)
    tokens = [
        tok
        for tok in re.findall(r"[a-zA-Z][a-zA-Z0-9_-]*", cleaned.lower())
        if tok not in _STOPWORDS
    ]
    if not tokens:
        return None
    label = " ".join(tokens[:3]).strip()
    return label or None


def _clean_custom_category_reply(text: str) -> tuple[str, str]:
    """Convert a short clarification reply like 'create category pet care' into (key, label)."""
    cleaned = re.sub(
        r"\b(?:add|put|create|map|assign|use|set|make|it|this|to|into|as|under|category|custom|new|a|an|the)\b",
        " ",
        text.lower(),
    )
    tokens = re.findall(r"[a-zA-Z0-9]+", cleaned)
    label = " ".join(tokens[:3]).strip()
    key = "_".join(tokens[:3]).strip("_")
    return key, label


_SET_VERB_RE = re.compile(
    r"\b(?:change|update|revise|modify|correct|set|replace|make\s+it|actually|instead|budget|monthly|is|are|was|equals?)\b|=",
    re.IGNORECASE,
)
_ADD_VERB_RE = re.compile(
    r"\b(?:add|additionally|plus|extra|more|another|increase|spent|spend|paid|pay|bought|buy|ordered|order|gave|give|top\s+up|on\s+top)\b",
    re.IGNORECASE,
)
_SUBTRACT_VERB_RE = re.compile(
    r"\b(?:reduce|decrease|subtract|deduct|cut|lower|less|refund|cashback|returned|got\s+back)\b",
    re.IGNORECASE,
)


def _detect_operation(
    clause: str,
    global_text: str,
    *,
    is_income: bool = False,
    is_bare_slot_reply: bool = False,
    is_percentage: bool = False,
) -> OperationType:
    lower = clause.lower()
    g_lower = global_text.lower()

    if any(k in lower for k in _REMOVE_KEYWORDS):
        return "remove"
    if _SUBTRACT_VERB_RE.search(lower):
        return "subtract"
    if _ADD_VERB_RE.search(lower):
        # For income, "pay 18k" isn't income; "earn" isn't in _ADD_VERB_RE; explicit "add/increase/extra" adds to income.
        return "add"
    if is_percentage or is_bare_slot_reply or is_income:
        return "set"
    if _SET_VERB_RE.search(lower) or _FROM_TO_RE.search(clause):
        return "set"
    if _SUBTRACT_VERB_RE.search(g_lower) and not _SET_VERB_RE.search(lower):
        return "subtract"
    if any(k in g_lower for k in _REVISION_KEYWORDS) and not _ADD_VERB_RE.search(lower):
        return "set"
    # Incremental spend phrasing without declarative "is/set/update" (e.g., "20Rs fuel", "milk 80")
    return "add"


def _split_clauses(text: str) -> list[str]:
    """Split multi-item utterances without breaking phrases like 'dining and entertainment'."""
    protected = re.sub(
        r"\bdining\s+and\s+entertainment\b",
        "dining_entertainment",
        text,
        flags=re.IGNORECASE,
    )
    parts = re.split(r"[,;&]+|\band\b", protected, flags=re.IGNORECASE)
    return [p.strip() for p in parts if p.strip()]


class RuleNLUExtractor:
    """Deterministic parser supporting multi-entity clauses, revisions, custom keywords, and clarification."""

    def __init__(self, taxonomy: CategoryTaxonomy | None = None) -> None:
        self.taxonomy = taxonomy or CategoryTaxonomy()

    def _extract_profile_name(self, text: str) -> Optional[str]:
        lower = text.lower()
        for key in (
            "entry_engineer",
            "grad_student",
            "overspending_household",
            "freelancer_partial",
        ):
            if key in lower or key.replace("_", " ") in lower:
                return key
        for alias, key in (
            ("engineer", "entry_engineer"),
            ("student", "grad_student"),
            ("overspending", "overspending_household"),
            ("household", "overspending_household"),
            ("deficit", "overspending_household"),
            ("freelancer", "freelancer_partial"),
        ):
            if alias in lower:
                return key
        return None

    def extract(
        self,
        normalized_text: str,
        last_asked_category: Optional[str] = None,
        last_referenced_category: Optional[str] = None,
        pending_clarification: Optional[dict[str, Any]] = None,
        custom_keywords: Optional[dict[str, str]] = None,
    ) -> NLUResult:
        """Parse normalized user text into a structured NLUResult."""
        text = normalized_text.strip()
        lower = text.lower()

        if not text:
            return NLUResult(intent="unknown", confidence=0.0, source="rule")

        if _GREET_RE.match(text):
            return NLUResult(intent="greet", confidence=0.95, source="rule")

        if any(k in lower for k in _RESET_KEYWORDS):
            return NLUResult(intent="reset", confidence=0.95, source="rule")

        if any(k in lower for k in _UNDO_KEYWORDS):
            return NLUResult(intent="undo", confidence=0.95, source="rule")

        if any(k in lower for k in _HELP_KEYWORDS):
            return NLUResult(intent="help", confidence=0.9, source="rule")

        if any(k in lower for k in _SAMPLE_KEYWORDS) or lower.startswith("load "):
            return NLUResult(
                intent="load_sample",
                profile_name=self._extract_profile_name(text),
                confidence=0.9,
                source="rule",
            )

        if any(k in lower for k in _MISSING_KEYWORDS):
            return NLUResult(intent="ask_missing", confidence=0.9, source="rule")

        has_numbers = bool(_NUMBER_RE.search(text))
        if any(k in lower for k in _LIST_CATEGORIES_KEYWORDS) and not has_numbers:
            return NLUResult(intent="list_categories", confidence=0.9, source="rule")

        if any(k in lower for k in _SUMMARY_KEYWORDS) and not has_numbers:
            return NLUResult(intent="ask_summary", confidence=0.9, source="rule")

        # Handle reply to a pending category clarification prompt
        if pending_clarification and not has_numbers:
            if lower in _CANCEL_WORDS or lower.startswith("cancel ") or lower.startswith("skip "):
                return NLUResult(
                    intent="clarify_category",
                    profile_name="cancel",
                    confidence=0.95,
                    source="rule",
                )
            matched_cats = self.taxonomy.find_all_categories(
                text, custom_keywords=custom_keywords
            )
            if matched_cats:
                return NLUResult(
                    intent="clarify_category",
                    items=[ExtractedItem(category=matched_cats[0][0])],
                    confidence=0.92,
                    source="rule",
                )
            if "?" not in text and len(text.split()) <= 6:
                custom_key, custom_label = _clean_custom_category_reply(text)
                if custom_key:
                    return NLUResult(
                        intent="clarify_category",
                        items=[
                            ExtractedItem(
                                category=custom_key,
                                unknown_label=custom_label,
                                raw_mention=text,
                            )
                        ],
                        confidence=0.82,
                        source="rule",
                    )

        # Guard: numberless sentences/questions that are not removal requests shouldn't trigger amount warnings.
        has_remove = any(k in lower for k in _REMOVE_KEYWORDS)
        if not has_numbers and not has_remove:
            return NLUResult(intent="unknown", confidence=0.25, source="rule")

        income_entries: list[tuple[float, OperationType]] = []
        income_source_entries: dict[str, list[tuple[float, OperationType]]] = {}
        income_amount: Optional[float] = None
        income_op: OperationType = "set"
        items: list[ExtractedItem] = []

        clauses = _split_clauses(text)
        prev_expense_op: Optional[OperationType] = None
        for clause in clauses:
            c_lower = clause.lower()
            income_source = _income_source_for_clause(c_lower)
            cats = self.taxonomy.find_all_categories(
                clause, custom_keywords=custom_keywords
            )
            is_third_party_salary = bool(_THIRD_PARTY_SALARY_RE.search(c_lower))
            has_income_word = (
                any(re.search(rf"\b{re.escape(k)}\b", c_lower) for k in _INCOME_KEYWORDS)
                or bool(re.search(r"\bmy\s+package\b", c_lower))
                or _has_fuzzy_income_keyword(c_lower, _STOPWORDS)
            )
            clause_amt, clause_is_pct = _extract_clause_amount(clause)
            is_pct_base_ref = bool(
                clause_is_pct
                and (
                    _PERCENT_OF_BASE_RE.search(c_lower)
                    or last_asked_category
                    or last_referenced_category
                )
            )
            stock_purchase = income_source == "stocks" and bool(_STOCK_SPEND_RE.search(c_lower))
            is_income_clause = (
                (income_source is not None or has_income_word)
                and (not cats or income_source is not None)
                and not is_third_party_salary
                and not is_pct_base_ref
                and not stock_purchase
            )

            if is_income_clause:
                if clause_amt is not None and not clause_is_pct:
                    operation = _detect_operation(clause, text, is_income=True)
                    income_entries.append((clause_amt, operation))
                    source = income_source or "salary"
                    income_source_entries.setdefault(source, []).append((clause_amt, operation))
                continue

            if not cats:
                cats = self.taxonomy.find_fuzzy_categories(
                    clause, exclude_words=_STOPWORDS
                )

            if cats:
                if len(cats) == 1:
                    canonical = cats[0][0]
                    if any(k in c_lower for k in _REMOVE_KEYWORDS):
                        amt, is_pct = None, False
                        op: OperationType = "remove"
                    else:
                        amt, is_pct = _extract_clause_amount(clause)
                        op = _detect_operation(clause, text, is_percentage=is_pct)
                        if (
                            prev_expense_op == "set"
                            and op == "add"
                            and not _ADD_VERB_RE.search(c_lower)
                            and not _SUBTRACT_VERB_RE.search(c_lower)
                        ):
                            op = "set"
                    if op == "remove" or amt is not None:
                        prev_expense_op = op
                        items.append(
                            ExtractedItem(
                                category=canonical,
                                amount=amt,
                                operation=op,
                                is_percentage=is_pct,
                                raw_mention=clause,
                            )
                        )
                else:
                    for idx, (canonical, start, end, _) in enumerate(cats):
                        next_start = cats[idx + 1][1] if idx + 1 < len(cats) else len(clause)
                        sub = clause[end:next_start]
                        sub_with_prefix = clause[:next_start] if idx == 0 else clause[start:next_start]
                        if any(k in sub_with_prefix.lower() for k in _REMOVE_KEYWORDS):
                            amt, is_pct = None, False
                            op = "remove"
                        else:
                            amt, is_pct = _extract_clause_amount(sub)
                            op = _detect_operation(
                                sub_with_prefix, text, is_percentage=is_pct
                            )
                        if op == "remove" or amt is not None:
                            prev_expense_op = op
                            items.append(
                                ExtractedItem(
                                    category=canonical,
                                    amount=amt,
                                    operation=op,
                                    is_percentage=is_pct,
                                    raw_mention=clause[start:next_start].strip(),
                                )
                            )
                continue

            # Clause has a number, no known category, and no income keyword:
            amt, is_pct = _extract_clause_amount(clause)
            if amt is not None:
                unknown_label = _extract_unknown_label(clause)
                is_revision_pronoun = any(k in c_lower for k in _REVISION_KEYWORDS)
                is_bare_slot = bool(last_asked_category and not unknown_label and not is_revision_pronoun and not _ADD_VERB_RE.search(c_lower) and not _SUBTRACT_VERB_RE.search(c_lower))
                op = _detect_operation(
                    clause,
                    text,
                    is_bare_slot_reply=is_bare_slot,
                    is_percentage=is_pct,
                )
                if unknown_label and not is_revision_pronoun:
                    items.append(
                        ExtractedItem(
                            category=None,
                            amount=amt,
                            operation=op,
                            is_percentage=is_pct,
                            needs_clarification=True,
                            unknown_label=unknown_label,
                            raw_mention=clause,
                        )
                    )
                elif last_asked_category or last_referenced_category:
                    items.append(
                        ExtractedItem(
                            category=None,
                            amount=amt,
                            operation=op,
                            is_percentage=is_pct,
                            needs_clarification=False,
                            raw_mention=clause,
                        )
                    )
                else:
                    items.append(
                        ExtractedItem(
                            category=None,
                            amount=amt,
                            operation=op,
                            is_percentage=is_pct,
                            needs_clarification=True,
                            unknown_label=unknown_label,
                            raw_mention=clause,
                        )
                    )

        if len(income_entries) == 1:
            income_amount, income_op = income_entries[0]
        elif len(income_entries) >= 2:
            if all(op == "subtract" for _, op in income_entries):
                income_amount = round(sum(amt for amt, _ in income_entries), 2)
                income_op = "subtract"
            elif all(op == "add" for _, op in income_entries):
                income_amount = round(sum(amt for amt, _ in income_entries), 2)
                income_op = "add"
            else:
                net = sum(-amt if op == "subtract" else amt for amt, op in income_entries)
                income_amount = round(max(0.0, net), 2)
                income_op = "set"

        income_sources: dict[str, float] = {}
        for source, entries in income_source_entries.items():
            income_sources[source] = round(sum(amount for amount, _ in entries), 2)
        is_revision = any(k in lower for k in _REVISION_KEYWORDS) or bool(
            _SUBTRACT_VERB_RE.search(lower)
        )
        if any(item.operation == "remove" for item in items) and len(items) == 1 and income_amount is None:
            intent = "remove_expense"
        elif items and is_revision:
            intent = "revise_amount"
        elif income_amount is not None and not items:
            intent = "revise_amount" if is_revision else "provide_income"
        elif items:
            intent = "add_expense"
        elif is_revision and has_remove:
            intent = "remove_expense"
        else:
            intent = "unknown"

        confidence = 0.88 if intent != "unknown" else 0.25
        return NLUResult(
            intent=intent,
            income_amount=income_amount,
            income_operation=income_op,
            income_sources=income_sources,
            items=items,
            confidence=confidence,
            source="rule",
        )
