"""Member 2: Canonical category taxonomy, synonym matching, and session keyword lookup."""

from __future__ import annotations

from difflib import SequenceMatcher
import json
import re
from pathlib import Path
from typing import Optional

from shared.config import get_config


_WORD_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")

_NOISE_ACTION_WORDS = frozenset(
    {
        "eat",
        "ate",
        "eating",
        "eaten",
        "drink",
        "drank",
        "drinking",
        "buy",
        "bought",
        "buying",
        "order",
        "ordered",
        "ordering",
        "purchase",
        "purchased",
        "purchasing",
        "take",
        "took",
        "taking",
        "get",
        "getting",
        "got",
        "had",
        "need",
        "needed",
        "want",
        "wanted",
        "cost",
        "costs",
        "costing",
        "item",
        "items",
        "thing",
        "things",
    }
)

_IRREGULAR_LEMMAS = {
    "groceries": "grocery",
    "utilities": "utility",
    "taxes": "tax",
    "medicines": "medicine",
    "movies": "movie",
    "shoes": "shoe",
    "clothes": "clothes",
    "accessories": "accessory",
    "supplies": "supply",
    "fees": "fee",
    "children": "child",
    "men": "man",
    "women": "woman",
}


def lemmatize_token(token: str) -> str:
    """Apply lightweight, dependency-free inflection/plural lemmatization."""
    word = token.lower().strip()
    if word.endswith("'s"):
        word = word[:-2]
    if len(word) < 4:
        return word
    if word in _IRREGULAR_LEMMAS:
        return _IRREGULAR_LEMMAS[word]
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("ches", "shes", "xes", "zes")) and len(word) > 4:
        return word[:-2]
    if word.endswith("s") and not word.endswith(("ss", "us", "sis", "ics", "ings")):
        return word[:-1]
    return word


def lemmatize_phrase(text: str) -> str:
    """Lemmatize each alphanumeric word token in a phrase."""
    tokens = _WORD_TOKEN_RE.findall(text.lower())
    return " ".join(lemmatize_token(tok) for tok in tokens)


def _compact_phrase(text: str) -> str:
    """Collapse spaces and punctuation so compound keyword variants align."""
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def _build_compact_custom_map(custom_keywords: dict[str, str] | None) -> dict[str, str]:
    """Index custom keywords by raw, lemmatized, and noise-stripped compact keys."""
    if not custom_keywords:
        return {}
    mapping: dict[str, str] = {}
    for kw, canonical in custom_keywords.items():
        for variant in (kw, lemmatize_phrase(kw)):
            compact = _compact_phrase(variant)
            if len(compact) >= 4:
                mapping[compact] = canonical
        core_tokens = [
            lemmatize_token(tok)
            for tok in _WORD_TOKEN_RE.findall(kw.lower())
            if tok not in _NOISE_ACTION_WORDS
        ]
        core_compact = "".join(core_tokens)
        if len(core_compact) >= 4:
            mapping[core_compact] = canonical
    return mapping


class CategoryTaxonomy:
    """Loads canonical budget categories and maps user synonyms + custom keywords."""

    def __init__(self, taxonomy_path: Path | None = None) -> None:
        cfg = get_config()
        payload = json.loads(
            (taxonomy_path or cfg.taxonomy_path).read_text(encoding="utf-8")
        )
        self.required_categories: list[str] = list(
            payload.get("required_categories", [])
        )
        self.categories: dict[str, dict] = dict(payload.get("categories", {}))

        # Build synonym -> canonical category pairs sorted longest-first for greedy matching.
        pairs: list[tuple[str, str]] = []
        for canonical, meta in self.categories.items():
            pairs.append((canonical.replace("_", " "), canonical))
            pairs.append((canonical, canonical))
            for syn in meta.get("synonyms", []):
                pairs.append((syn.lower().strip(), canonical))
        self._synonym_pairs = sorted(
            set(pairs), key=lambda p: len(p[0]), reverse=True
        )
        self._lemma_map: dict[str, str] = {}
        for syn, canonical in self._synonym_pairs:
            lemma_key = lemmatize_phrase(syn)
            if lemma_key and lemma_key not in self._lemma_map:
                self._lemma_map[lemma_key] = canonical
        self._single_word_synonyms: list[tuple[str, str]] = [
            (syn, cat)
            for syn, cat in self._synonym_pairs
            if " " not in syn and "_" not in syn and len(syn) >= 4
        ]

    def _combined_pairs(
        self, custom_keywords: dict[str, str] | None = None
    ) -> list[tuple[str, str]]:
        if not custom_keywords:
            return self._synonym_pairs
        extra: list[tuple[str, str]] = []
        for kw, canonical in custom_keywords.items():
            kw_clean = kw.lower().strip()
            if kw_clean:
                extra.append((kw_clean, canonical))
                spaced = re.sub(r"[-_]+", " ", kw_clean).strip()
                if spaced:
                    extra.append((spaced, canonical))
                    if " " in spaced:
                        extra.append((spaced.replace(" ", "-"), canonical))
            cat_clean = canonical.lower().strip()
            if cat_clean:
                extra.append((cat_clean.replace("_", " "), canonical))
                extra.append((cat_clean, canonical))
        merged = set(self._synonym_pairs).union(extra)
        return sorted(merged, key=lambda p: len(p[0]), reverse=True)

    def normalize_category(
        self,
        raw_category: str | None,
        custom_keywords: dict[str, str] | None = None,
    ) -> Optional[str]:
        """Map an arbitrary category phrase to a canonical or custom category key."""
        if not raw_category:
            return None
        cleaned = raw_category.lower().strip()
        if cleaned in self.categories:
            return cleaned
        if custom_keywords:
            if cleaned in custom_keywords:
                return custom_keywords[cleaned]
            if cleaned.replace(" ", "_") in set(custom_keywords.values()):
                return cleaned.replace(" ", "_")
            compact_map = _build_compact_custom_map(custom_keywords)
            compact_cleaned = _compact_phrase(lemmatize_phrase(cleaned))
            if compact_cleaned in compact_map:
                return compact_map[compact_cleaned]
            raw_compact = _compact_phrase(cleaned)
            if raw_compact in compact_map:
                return compact_map[raw_compact]
        for synonym, canonical in self._combined_pairs(custom_keywords):
            if re.search(rf"\b{re.escape(synonym)}\b", cleaned):
                return canonical
        lemma_cleaned = lemmatize_phrase(cleaned)
        if lemma_cleaned in self._lemma_map:
            return self._lemma_map[lemma_cleaned]
        return None

    def find_all_categories(
        self,
        text: str,
        custom_keywords: dict[str, str] | None = None,
    ) -> list[tuple[str, int, int, str]]:
        """Find non-overlapping category mentions with character spans in text."""
        lower = text.lower()
        matches: list[tuple[str, int, int, str]] = []
        occupied: list[tuple[int, int]] = []

        for synonym, canonical in self._combined_pairs(custom_keywords):
            pattern = re.compile(rf"\b{re.escape(synonym)}\b")
            for m in pattern.finditer(lower):
                start, end = m.span()
                if any(not (end <= s or start >= e) for s, e in occupied):
                    continue
                occupied.append((start, end))
                matches.append((canonical, start, end, m.group(0)))

        compact_map = _build_compact_custom_map(custom_keywords)
        tokens = list(_WORD_TOKEN_RE.finditer(lower))
        if tokens and (compact_map or self._lemma_map):
            max_span = min(5, len(tokens))
            for span_len in range(max_span, 0, -1):
                for idx in range(len(tokens) - span_len + 1):
                    first = tokens[idx]
                    last = tokens[idx + span_len - 1]
                    start, end = first.start(), last.end()
                    if any(not (end <= s or start >= e) for s, e in occupied):
                        continue
                    raw_span = lower[start:end]
                    if re.search(r"[^a-z0-9\s\-_']", raw_span):
                        continue
                    lemma_span = lemmatize_phrase(raw_span)
                    canonical: Optional[str] = None
                    if compact_map:
                        canonical = compact_map.get(_compact_phrase(lemma_span)) or compact_map.get(
                            _compact_phrase(raw_span)
                        )
                    if canonical is None:
                        canonical = self._lemma_map.get(lemma_span)
                    if canonical is not None:
                        occupied.append((start, end))
                        matches.append((canonical, start, end, text[start:end]))

        matches.sort(key=lambda item: item[1])
        return matches

    def find_fuzzy_categories(
        self,
        text: str,
        exclude_words: set[str] | None = None,
        min_ratio: float = 0.80,
    ) -> list[tuple[str, int, int, str]]:
        """Fallback single-word typo matcher (e.g., 'grocreis' -> 'groceries')."""
        skip = exclude_words or set()
        matches: list[tuple[str, int, int, str]] = []
        for m in re.finditer(r"\b([a-zA-Z]{4,})\b", text.lower()):
            token = m.group(1)
            if token in skip:
                continue
            best_cat: Optional[str] = None
            best_ratio = 0.0
            for syn, canonical in self._single_word_synonyms:
                if abs(len(token) - len(syn)) > 2:
                    continue
                ratio = SequenceMatcher(None, token, syn).ratio()
                if ratio >= min_ratio and (token[0] == syn[0] or ratio >= 0.86):
                    if ratio > best_ratio:
                        best_ratio = ratio
                        best_cat = canonical
            if best_cat is not None:
                matches.append((best_cat, m.start(), m.end(), m.group(0)))
        return matches

    def display_name(self, category: str) -> str:
        """Return human-friendly display name for a canonical or custom category."""
        meta = self.categories.get(category, {})
        return str(meta.get("display_name", category.replace("_", " ").title()))

    def get_category_guide(self) -> list[dict[str, str]]:
        """Return structured metadata and sample keywords for all built-in categories."""
        guide: list[dict[str, str]] = []
        for key, meta in self.categories.items():
            syns = meta.get("synonyms", [])[:6]
            guide.append(
                {
                    "key": key,
                    "display_name": str(meta.get("display_name", key)),
                    "bucket": str(meta.get("bucket", "wants")),
                    "keywords": ", ".join(syns),
                }
            )
        return guide
