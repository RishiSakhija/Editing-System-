"""
AutoEdit Pro — Prompt Builder
Constructs skill-aware prompts for LLM edit decisions.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from autoedit.config import get_settings
from autoedit.decision.edit_schema import (
    DecisionPrompt,
    DecisionContext,
    EditDecisionList,
    EDIT_DECISION_JSON_SCHEMA,
    FewShotExample,
)
from autoedit.skills.loader import SkillPack
from autoedit.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class PromptConfig:
    """Prompt building configuration."""
    max_transcript_chars: int = 8000
    max_few_shots: int = 8
    few_shot_diversity: float = 0.7
    include_analysis: bool = True
    include_skill_defaults: bool = True
    include_user_prefs: bool = True


def build_decision_prompt(
    context: DecisionContext,
    skill_pack: SkillPack,
    user_preferences: dict[str, Any] | None = None,
    config: PromptConfig | None = None,
) -> DecisionPrompt:
    """
    Build complete prompt for edit decision LLM.

    Args:
        context: DecisionContext with all analysis data
        skill_pack: Loaded skill pack with few-shots and defaults
        user_preferences: Optional user preference overrides
        config: PromptConfig for tuning

    Returns:
        DecisionPrompt ready for LLM
    """
    config = config or PromptConfig()

    # Select relevant few-shots
    few_shots = select_few_shots(
        skill_pack.few_shots,
        context,
        k=config.max_few_shots,
        diversity=config.few_shot_diversity,
    )

    # Build system prompt
    system = build_system_prompt(skill_pack, config)

    # Build user prompt with context
    user = build_user_prompt(context, skill_pack, user_preferences, few_shots, config)

    return DecisionPrompt(
        system=system,
        user=user,
        schema=EDIT_DECISION_JSON_SCHEMA,
        examples=few_shots,
    )


def build_system_prompt(skill_pack: SkillPack, config: PromptConfig) -> str:
    """Build system prompt with role and instructions."""
    style = skill_pack.style_defaults

    return f"""You are an expert video editor AI for talking-head educational content.
Your job: Analyze the transcript + context → output structured edit decisions.

SKILL PACK: {skill_pack.metadata.name} v{skill_pack.metadata.version}
STYLE: {skill_pack.metadata.description}

CAPTION DEFAULTS:
- Font: {style.caption.font_family} {style.caption.font_weight}
- Animation: {style.caption.animation}
- Position: {style.caption.position}
- Max chars/line: {style.caption.max_chars_per_line}

MUSIC DEFAULTS:
- Genres: {', '.join(style.music.genres)}
- Moods: {', '.join(style.music.moods)}
- BPM: {style.music.bpm_range[0]}-{style.music.bpm_range[1]}
- Ducking: {style.music.ducking_db}dB

TRANSITION DEFAULTS:
- Default: {style.transitions.default.get('type', 'smooth_crossfade')} {style.transitions.default.get('duration', 0.4)}s
- Emphasis: {style.transitions.emphasis.get('type', 'zoom_punch')} {style.transitions.emphasis.get('duration', 0.6)}s

PACING DEFAULTS:
- Max silence keep: {style.pacing.max_silence_keep}s
- Min cut interval: {style.pacing.min_cut_interval}s
- Beat sync: {style.pacing.beat_sync_tolerance}s tolerance

RULES:
1. Output ONLY valid JSON matching the schema
2. Timestamps in seconds from video start
3. No overlapping cuts
4. All decisions within video duration
4. Confidence 0-1 (be honest)
5. Reason: one clear sentence per decision
6. Prefer fewer, higher-impact decisions over many small ones
7. Use skill pack few-shots as style guide
8. Apply user preferences when provided"""


def build_user_prompt(
    context: DecisionContext,
    skill_pack: SkillPack,
    user_preferences: dict[str, Any] | None,
    few_shots: list[dict],
    config: PromptConfig,
) -> str:
    """Build user prompt with all context."""
    parts = []

    # Video info
    parts.append(f"VIDEO: {context.video_duration:.1f}s, {context.video_width}x{context.video_height} @ {context.fps}fps")

    # Transcript (truncated)
    transcript = context.transcript_text
    if len(transcript) > config.max_transcript_chars:
        transcript = transcript[:config.max_transcript_chars] + "... [truncated]"
    parts.append(f"TRANSCRIPT:\n{transcript}")

    # Analysis summaries
    if config.include_analysis:
        if context.scenes:
            parts.append(f"SCENES: {len(context.scenes)} detected")
        if context.faces:
            parts.append(f"FACES: {len(context.faces)} tracks")
        if context.beats:
            parts.append(f"BEATS: {len(context.beats)} detected, tempo ~{60/(context.beats[1]-context.beats[0]) if len(context.beats)>1 else 120:.0f} BPM")
        if context.audio_quality:
            aq = context.audio_quality
            parts.append(f"AUDIO: LUFS={aq.get('integrated_lufs', 'N/A')}, SNR={aq.get('snr_db', 'N/A')}dB, Clarity={aq.get('speech_clarity', 'N/A')}")

    # Script alignment
    if context.script_segments:
        parts.append(f"SCRIPT SEGMENTS: {len(context.script_segments)} aligned")

    # Few-shot examples
    if few_shots:
        parts.append("FEW-SHOT EXAMPLES (follow this style):")
        for i, ex in enumerate(few_shots, 1):
            parts.append(f"\n--- Example {i} ---")
            parts.append(f"Context: {ex.get('context', 'N/A')}")
            parts.append(f"Transcript: {ex.get('transcript', 'N/A')}")
            parts.append(f"Decisions: {json.dumps(ex.get('decisions', []), indent=2)}")

    # User preferences
    if config.include_user_prefs and user_preferences:
        parts.append(f"\nUSER PREFERENCES (override skill defaults):")
        parts.append(json.dumps(user_preferences, indent=2))

    # Skill defaults
    if config.include_skill_defaults:
        parts.append(f"\nSKILL DEFAULTS (apply unless overridden):")
        parts.append(json.dumps({
            "caption": skill_pack.style_defaults.caption.model_dump() if hasattr(skill_pack.style_defaults.caption, 'model_dump') else skill_pack.style_defaults.caption,
            "music": skill_pack.style_defaults.music.model_dump() if hasattr(skill_pack.style_defaults.music, 'model_dump') else skill_pack.style_defaults.music,
            "transitions": skill_pack.style_defaults.transitions.model_dump() if hasattr(skill_pack.style_defaults.transitions, 'model_dump') else skill_pack.style_defaults.transitions,
            "pacing": skill_pack.style_defaults.pacing.model_dump() if hasattr(skill_pack.style_defaults.pacing, 'model_dump') else skill_pack.style_defaults.pacing,
        }, indent=2))

    # Output instruction
    parts.append(f"""
OUTPUT: JSON with this schema:
{json.dumps(EDIT_DECISION_JSON_SCHEMA, indent=2)}

Generate edit decisions for the ENTIRE video (0 to {context.video_duration:.1f}s).
Focus on: cuts (silence/fillers), zooms (emphasis), b-roll (visualization), captions (highlights), transitions, music cues.
""")

    return "\n".join(parts)


def select_few_shots(
    all_shots: list[dict],
    context: DecisionContext,
    k: int = 8,
    diversity: float = 0.7,
) -> list[dict]:
    """
    Select diverse few-shot examples using MMR (Maximal Marginal Relevance).
    """
    if not all_shots:
        return []

    if len(all_shots) <= k:
        return all_shots

    # Simple relevance: prefer examples matching context type
    # For now, return first k (can be enhanced with embeddings)
    return all_shots[:k]


def build_refinement_prompt(
    original_decisions: EditDecisionList,
    user_feedback: str,
    context: DecisionContext,
) -> DecisionPrompt:
    """Build prompt for refining decisions based on user feedback."""
    system = """You are refining edit decisions based on user feedback.
Keep the same JSON schema. Only modify what the user requested."""

    user = f"""
ORIGINAL DECISIONS:
{original_decisions.model_dump_json(indent=2)}

USER FEEDBACK:
{user_feedback}

CONTEXT:
Video duration: {context.video_duration:.1f}s
Transcript: {context.transcript_text[:2000]}...

Output refined decisions as JSON.
"""

    return DecisionPrompt(
        system=system,
        user=user,
        schema=EDIT_DECISION_JSON_SCHEMA,
    )


def estimate_prompt_tokens(prompt: DecisionPrompt) -> int:
    """Rough token estimate for prompt."""
    # ~4 chars per token
    total_chars = len(prompt.system) + len(prompt.user)
    return total_chars // 4