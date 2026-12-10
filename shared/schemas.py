"""Shared data contracts defining module boundaries across Members 1–4."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Optional

IntentType = Literal[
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
]

OperationType = Literal["set", "add", "subtract", "remove"]


@dataclass
class PreprocessedInput:
    """Output of Member 1's InputPreprocessor consumed by Member 2's NLU."""

    session_id: str
    raw_text: str
    normalized_text: str
    is_valid: bool = True
    validation_error: Optional[str] = None
    has_negative_number: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ExtractedItem:
    """A single structured budget line-item parsed from a user utterance."""

    category: Optional[str] = None
    amount: Optional[float] = None
    operation: OperationType = "set"
    is_percentage: bool = False
    needs_clarification: bool = False
    unknown_label: Optional[str] = None
    raw_mention: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class NLUResult:
    """Output of Member 2's NLUExtractor consumed by Member 3's DialogueManager."""

    intent: IntentType = "unknown"
    income_amount: Optional[float] = None
    income_operation: OperationType = "set"
    items: list[ExtractedItem] = field(default_factory=list)
    income_sources: dict[str, float] = field(default_factory=dict)
    profile_name: Optional[str] = None
    confidence: float = 0.0
    source: Literal["llm", "rule_fallback", "rule"] = "rule"
    latency_ms: float = 0.0
    error_reason: Optional[str] = None
    frequency_note: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "intent": self.intent,
            "income_amount": self.income_amount,
            "income_operation": self.income_operation,
            "income_sources": dict(self.income_sources),
            "items": [item.to_dict() for item in self.items],
            "profile_name": self.profile_name,
            "confidence": self.confidence,
            "source": self.source,
            "latency_ms": round(self.latency_ms, 2),
            "error_reason": self.error_reason,
            "frequency_note": self.frequency_note,
        }


@dataclass
class DialogueState:
    """Persisted multi-turn conversation state managed by Member 3."""

    session_id: str
    turn_count: int = 0
    income: float = 0.0
    income_sources: dict[str, float] = field(default_factory=dict)
    expenses: dict[str, float] = field(default_factory=dict)
    required_categories: list[str] = field(
        default_factory=lambda: ["housing", "utilities", "groceries", "transport"]
    )
    last_asked_category: Optional[str] = None
    last_referenced_category: Optional[str] = None
    pending_clarification: Optional[dict[str, Any]] = None
    custom_keywords: dict[str, str] = field(default_factory=dict)
    revision_history: list[dict[str, Any]] = field(default_factory=list)
    undo_stack: list[dict[str, Any]] = field(default_factory=list)
    recent_turns: list[dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "DialogueState":
        income = float(payload.get("income", 0.0))
        income_sources = {
            str(k): float(v)
            for k, v in (payload.get("income_sources") or {}).items()
        }
        # Older saved sessions only stored a scalar total; treat it as salary so
        # adding other sources later preserves the existing budget value.
        if not income_sources and income > 0:
            income_sources = {"salary": income}
        return cls(
            session_id=payload["session_id"],
            turn_count=int(payload.get("turn_count", 0)),
            income=income,
            income_sources=income_sources,
            expenses={k: float(v) for k, v in payload.get("expenses", {}).items()},
            required_categories=list(
                payload.get(
                    "required_categories",
                    ["housing", "utilities", "groceries", "transport"],
                )
            ),
            last_asked_category=payload.get("last_asked_category"),
            last_referenced_category=payload.get("last_referenced_category"),
            pending_clarification=payload.get("pending_clarification"),
            custom_keywords={
                str(k): str(v) for k, v in payload.get("custom_keywords", {}).items()
            },
            revision_history=list(payload.get("revision_history", [])),
            undo_stack=list(payload.get("undo_stack", [])),
            recent_turns=list(payload.get("recent_turns", [])),
        )


@dataclass
class BudgetSnapshot:
    """Action & state summary passed from Member 3 to Member 4."""

    session_id: str
    income: float
    expenses: dict[str, float]
    missing_categories: list[str]
    next_prompt_category: Optional[str]
    actions_taken: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    pending_clarification: Optional[dict[str, Any]] = None
    custom_keywords: dict[str, str] = field(default_factory=dict)
    show_summary: bool = True
    income_sources: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CategoryMetric:
    """Per-category breakdown computed by Member 4."""

    category: str
    amount: float
    pct_of_income: float
    pct_of_expenses: float
    bucket: str  # needs | wants | savings

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BudgetReport:
    """Deterministic calculation and policy advice returned by Member 4."""

    total_income: float
    total_expenses: float
    net_balance: float
    savings_rate_pct: float
    category_breakdown: dict[str, CategoryMetric] = field(default_factory=dict)
    bucket_totals: dict[str, float] = field(default_factory=dict)
    bucket_percentages: dict[str, float] = field(default_factory=dict)
    alerts: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_income": round(self.total_income, 2),
            "total_expenses": round(self.total_expenses, 2),
            "net_balance": round(self.net_balance, 2),
            "savings_rate_pct": round(self.savings_rate_pct, 2),
            "category_breakdown": {
                k: v.to_dict() for k, v in self.category_breakdown.items()
            },
            "bucket_totals": {k: round(v, 2) for k, v in self.bucket_totals.items()},
            "bucket_percentages": {
                k: round(v, 2) for k, v in self.bucket_percentages.items()
            },
            "alerts": self.alerts,
            "recommendations": self.recommendations,
        }


@dataclass
class AssistantResponse:
    """Final turn output returned by Member 1's orchestrator/API."""

    session_id: str
    reply_text: str
    nlu_result: NLUResult
    snapshot: BudgetSnapshot
    report: BudgetReport

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "reply_text": self.reply_text,
            "nlu_result": self.nlu_result.to_dict(),
            "snapshot": self.snapshot.to_dict(),
            "report": self.report.to_dict(),
        }
