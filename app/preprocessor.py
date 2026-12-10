"""Member 1: Input sanitization, currency normalization, and validation."""

from __future__ import annotations

import re

from shared.schemas import PreprocessedInput

MAX_INPUT_CHARS = 1000

_NEGATIVE_RE = re.compile(r"(?<!\w)-\s*\d+(?:\.\d+)?|\bminus\s+\d+(?:\.\d+)?", re.IGNORECASE)
_COMMA_NUMBER_RE = re.compile(r"(\d),(?=\d)")
_RUPEE_SUFFIX_RE = re.compile(r"(\d(?:\.\d+)?\s*[kKlL]?)\s*/-(?=\s|$|[,.;:!?])")
_LPA_RE = re.compile(
    r"(?<![a-zA-Z0-9.])(\d+(?:\.\d+)?)\s*"
    r"l\s*\.?\s*p\s*\.?\s*a\.?(?![a-zA-Z])",
    re.IGNORECASE,
)
_ANNUAL_AMOUNT_RE = re.compile(
    r"(?<![a-zA-Z0-9.])"
    r"(\d+(?:\.\d+)?)\s*(lakhs?|lacs?|k)?\s*"
    r"(?:per\s+(?:annum|year)|a\s+year|annually|per\s+annually)\b",
    re.IGNORECASE,
)
_LAKH_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:lakhs?|lacs?|L)\b", re.IGNORECASE)
_THOUSAND_RE = re.compile(r"(\d+(?:\.\d+)?)\s*[kK]\b")
_CURRENCY_RE = re.compile(
    r"₹|(?<![a-zA-Z])inr(?![a-zA-Z])|(?:(?<=\d)|(?<![a-zA-Z]))rs\.?(?=\s|\d|$)",
    re.IGNORECASE,
)


def _scale_match(pattern: re.Pattern[str], multiplier: float, text: str) -> str:
    def _replace(match: re.Match[str]) -> str:
        val = float(match.group(1)) * multiplier
        return str(int(val)) if val.is_integer() else f"{val:.2f}"

    return pattern.sub(_replace, text)


class InputPreprocessor:
    """Normalizes currency shorthand and rejects malformed or negative inputs."""

    def process(self, session_id: str, raw_text: str | None) -> PreprocessedInput:
        """Clean raw user input and return a PreprocessedInput contract."""
        raw = "" if raw_text is None else str(raw_text)
        collapsed = re.sub(r"\s+", " ", raw).strip()

        if not collapsed:
            return PreprocessedInput(
                session_id=session_id,
                raw_text=raw,
                normalized_text="",
                is_valid=False,
                validation_error="Please enter a non-empty message (e.g., 'My salary is 60k, rent 18k').",
            )

        if len(collapsed) > MAX_INPUT_CHARS:
            return PreprocessedInput(
                session_id=session_id,
                raw_text=raw,
                normalized_text=collapsed[:MAX_INPUT_CHARS],
                is_valid=False,
                validation_error=f"Message is too long ({len(collapsed)} chars). Keep turns under {MAX_INPUT_CHARS} characters.",
            )

        # Strip commas inside numbers first (e.g. 1,25,000 -> 125000, 12,500 -> 12500)
        normalized = collapsed
        while _COMMA_NUMBER_RE.search(normalized):
            normalized = _COMMA_NUMBER_RE.sub(r"\1", normalized)

        # Check negative numbers after removing commas
        has_negative = bool(_NEGATIVE_RE.search(normalized))

        # Replace currency tokens and Indian '/-' suffixes while keeping word boundaries separated.
        normalized = _CURRENCY_RE.sub(" ", normalized)
        normalized = _RUPEE_SUFFIX_RE.sub(r"\1", normalized)

        # LPA is annual compensation; the budget is monthly, so canonicalize it to monthly income.
        def _monthly_lpa(match: re.Match[str]) -> str:
            monthly_amount = float(match.group(1)) * 100_000.0 / 12.0
            return f"monthly income {monthly_amount:.2f}"

        normalized = _LPA_RE.sub(_monthly_lpa, normalized)

        # Annual amounts may describe expenses as well as income. Preserve the
        # surrounding phrase/category and only normalize the amount and period.
        def _monthly_annual_amount(match: re.Match[str]) -> str:
            amount = float(match.group(1))
            unit = (match.group(2) or "").lower()
            if unit in {"lakh", "lakhs", "lac", "lacs"}:
                amount *= 100_000.0
            elif unit == "k":
                amount *= 1_000.0
            monthly_amount = amount / 12.0
            formatted = f"{monthly_amount:.2f}".rstrip("0").rstrip(".")
            return f"{formatted} per month"

        normalized = _ANNUAL_AMOUNT_RE.sub(_monthly_annual_amount, normalized)
        normalized = _scale_match(_LAKH_RE, 100_000.0, normalized)
        normalized = _scale_match(_THOUSAND_RE, 1_000.0, normalized)
        normalized = re.sub(r"\s+", " ", normalized).strip()

        return PreprocessedInput(
            session_id=session_id,
            raw_text=collapsed,
            normalized_text=normalized,
            is_valid=True,
            has_negative_number=has_negative,
        )
