"""
AutoEdit Pro — Decision Engine
LLM-powered edit decisions with structured output.
"""

from .llm_client import LLMResponse, OllamaClient, create_llm_client
from .prompt_builder import (
    build_decision_prompt,
    build_refinement_prompt,
    DecisionPrompt,
    PromptConfig,
    select_few_shots,
    estimate_prompt_tokens,
)
from .edit_schema import (
    EditDecision,
    EditDecisionList,
    EditAction,
    EditDecisionBase,
    CutDecision,
    ZoomDecision,
    BRollDecision,
    CaptionDecision,
    CaptionHighlightDecision,
    TransitionDecision,
    MusicCueDecision,
    SFXDecision,
    ColorDecision,
    SpeedDecision,
    DecisionContext,
    DecisionPrompt,
    FewShotExample,
    EDIT_DECISION_JSON_SCHEMA,
    ValidationResult,
)
from .validator import (
    validate_decisions,
    ValidationResult,
    DecisionValidator,
    ValidationConfig,
)

__all__ = [
    # LLM Client
    "LLMResponse",
    "OllamaClient",
    "create_llm_client",
    # Prompt Builder
    "build_decision_prompt",
    "build_refinement_prompt",
    "DecisionPrompt",
    "PromptConfig",
    "select_few_shots",
    "estimate_prompt_tokens",
    # Schema
    "EditDecision",
    "EditDecisionList",
    "EditAction",
    "EditDecisionBase",
    "CutDecision",
    "ZoomDecision",
    "BRollDecision",
    "CaptionDecision",
    "CaptionHighlightDecision",
    "TransitionDecision",
    "MusicCueDecision",
    "SFXDecision",
    "ColorDecision",
    "SpeedDecision",
    "DecisionContext",
    "DecisionPrompt",
    "FewShotExample",
    "EDIT_DECISION_JSON_SCHEMA",
    # Validator
    "validate_decisions",
    "ValidationResult",
    "DecisionValidator",
    "ValidationConfig",
]