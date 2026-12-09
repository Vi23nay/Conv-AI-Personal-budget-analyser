"""Member 1: End-to-end turn orchestrator connecting Members 1, 2, 3, and 4."""

from __future__ import annotations

from app.preprocessor import InputPreprocessor
from app.responder import ResponseGenerator
from dialogue.state_manager import DialogueManager
from dialogue.storage import SessionStore
from engine.advisor import BudgetAdvisor
from engine.calculator import BudgetCalculator
from nlu.extractor import NLUExtractor
from nlu.taxonomy import CategoryTaxonomy
from shared.config import AppConfig, get_config
from shared.schemas import AssistantResponse, DialogueState


class BudgetAssistant:
    """Coordinates the full conversational pipeline across all 4 member modules."""

    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or get_config()
        self.taxonomy = CategoryTaxonomy(self.config.taxonomy_path)
        self.preprocessor = InputPreprocessor()
        self.nlu = NLUExtractor(config=self.config, taxonomy=self.taxonomy)
        self.store = SessionStore(db_path=self.config.session_db_path)
        self.dialogue = DialogueManager(store=self.store)
        self.calculator = BudgetCalculator(taxonomy_path=self.config.taxonomy_path)
        self.advisor = BudgetAdvisor(
            rules_path=self.config.rules_path,
            profiles_path=self.config.profiles_path,
        )
        self.responder = ResponseGenerator(taxonomy=self.taxonomy)

    def ensure_llm_ready(self) -> tuple[bool, str]:
        """Verify hybrid/llm mode and LLM backend readiness for interactive runtimes."""
        return self.nlu.verify_llm_ready()

    def handle_turn(self, session_id: str, user_text: str) -> AssistantResponse:
        """Process one user turn through Preprocessing -> NLU -> Dialogue -> Engine -> Responder."""
        preprocessed = self.preprocessor.process(session_id=session_id, raw_text=user_text)
        current_state = self.dialogue.load_state(session_id)

        if preprocessed.is_valid and not preprocessed.has_negative_number:
            nlu_result = self.nlu.extract(
                preprocessed.normalized_text,
                last_asked_category=current_state.last_asked_category,
                last_referenced_category=current_state.last_referenced_category,
                pending_clarification=current_state.pending_clarification,
                custom_keywords=current_state.custom_keywords,
                recent_turns=current_state.recent_turns[-4:],
            )
        else:
            from shared.schemas import NLUResult

            nlu_result = NLUResult(intent="unknown", confidence=0.0, source="rule")

        _, snapshot = self.dialogue.apply_turn(
            session_id=session_id,
            preprocessed=preprocessed,
            nlu=nlu_result,
            profile_loader=self.advisor.get_profile,
        )
        report = self.calculator.calculate(snapshot)
        report = self.advisor.evaluate(report)
        reply_text = self.responder.generate(nlu=nlu_result, snapshot=snapshot, report=report)
        self.dialogue.record_assistant_turn(session_id, reply_text)

        return AssistantResponse(
            session_id=session_id,
            reply_text=reply_text,
            nlu_result=nlu_result,
            snapshot=snapshot,
            report=report,
        )

    def get_state(self, session_id: str) -> DialogueState:
        """Return persisted DialogueState for a session."""
        return self.dialogue.load_state(session_id)

    def reset_session(self, session_id: str) -> AssistantResponse:
        """Reset a session cleanly via the standard turn pipeline."""
        return self.handle_turn(session_id, "reset")

    def list_profiles(self) -> dict:
        """Return synthetic demo profiles from Member 4's advisor."""
        return self.advisor.list_profiles()
