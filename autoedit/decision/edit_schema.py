"""
AutoEdit Pro — Edit Decision Schema
Pydantic models for structured LLM output with validation.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class EditAction(str, Enum):
    """Types of edit decisions."""
    CUT = "cut"
    ZOOM = "zoom"
    BROLL = "broll"
    CAPTION = "caption"
    CAPTION_HIGHLIGHT = "caption_highlight"
    TRANSITION = "transition"
    MUSIC_CUE = "music_cue"
    SFX = "sfx"
    COLOR = "color"
    SPEED = "speed"


class TransitionType(str, Enum):
    """Transition types."""
    CROSSFADE = "crossfade"
    SMOOTH_CROSSFADE = "smooth_crossfade"
    ZOOM_PUNCH = "zoom_punch"
    WHIP_PAN = "whip_pan"
    MATCH_CUT = "match_cut"
    FADE_TO_BLACK = "fade_to_black"
    FADE_FROM_BLACK = "fade_from_black"
    DIPOLE = "dipole"
    SLIDE = "slide"


class ZoomTrigger(str, Enum):
    """What triggers a zoom."""
    KEY_INSIGHT = "key_insight"
    TECHNICAL_TERM = "technical_term"
    EMPHASIS = "emphasis"
    SUMMARY = "summary"
    QUESTION = "question"
    DATA_POINT = "data_point"
    SECTION_TITLE = "section_title"


class CaptionStyle(str, Enum):
    """Caption highlight styles."""
    BOLD = "bold"
    BOLD_ACCENT = "bold_accent"
    BOLD_NUMBER = "bold_number"
    ITALIC = "italic"
    UNDERLINE = "underline"
    HIGHLIGHT = "highlight"
    SECTION_TITLE = "section_title"


class EditDecisionBase(BaseModel):
    """Base edit decision with common fields."""
    action: EditAction
    timestamp: float = Field(ge=0, description="Seconds from video start")
    duration: float | None = Field(default=None, gt=0, description="Duration in seconds")
    confidence: float = Field(default=0.8, ge=0, le=1, description="Decision confidence 0-1")
    reason: str = Field(min_length=1, description="Human-readable reason")
    metadata: dict[str, Any] = Field(default_factory=dict)


class CutDecision(EditDecisionBase):
    """Cut/remove segment."""
    action: Literal[EditAction.CUT] = EditAction.CUT
    duration: float = Field(gt=0, description="Duration to cut")
    params: dict = Field(default_factory=dict)

    @field_validator("params")
    @classmethod
    def validate_cut_params(cls, v):
        allowed = {"remove_silence", "remove_fillers", "keep_duration"}
        for k in v:
            if k not in allowed:
                raise ValueError(f"Invalid cut param: {k}. Allowed: {allowed}")
        return v


class ZoomDecision(EditDecisionBase):
    """Zoom/punch-in on speaker."""
    action: Literal[EditAction.ZOOM] = EditAction.ZOOM
    intensity: float = Field(default=1.2, ge=1.0, le=3.0, description="Zoom factor")
    duration: float = Field(default=2.0, gt=0, le=10, description="Zoom hold duration")
    params: dict = Field(default_factory=dict)

    @field_validator("params")
    @classmethod
    def validate_zoom_params(cls, v):
        allowed = {"trigger", "easing", "anchor"}
        for k in v:
            if k not in allowed:
                raise ValueError(f"Invalid zoom param: {k}. Allowed: {allowed}")
        if "trigger" in v and v["trigger"] not in [t.value for t in ZoomTrigger]:
            raise ValueError(f"Invalid zoom trigger: {v['trigger']}")
        return v


class BRollDecision(EditDecisionBase):
    """Insert B-roll footage."""
    action: Literal[EditAction.BROLL] = EditAction.BROLL
    duration: float = Field(default=5.0, gt=0, le=30, description="B-roll duration")
    params: dict = Field(default_factory=dict)

    @field_validator("params")
    @classmethod
    def validate_broll_params(cls, v):
        required = {"query"}
        for k in required:
            if k not in v:
                raise ValueError(f"Missing required broll param: {k}")
        allowed = {"query", "sources", "min_relevance", "aspect_ratio", "min_duration", "max_duration"}
        for k in v:
            if k not in allowed:
                raise ValueError(f"Invalid broll param: {k}. Allowed: {allowed}")
        if "sources" in v:
            for src in v["sources"]:
                if src not in ["pexels", "pixabay", "unsplash", "coverr"]:
                    raise ValueError(f"Invalid source: {src}")
        return v


class CaptionDecision(EditDecisionBase):
    """Caption styling/animation."""
    action: Literal[EditAction.CAPTION] = EditAction.CAPTION
    params: dict = Field(default_factory=dict)

    @field_validator("params")
    @classmethod
    def validate_caption_params(cls, v):
        allowed = {"animation", "position", "font", "size", "color", "stroke", "max_chars_per_line"}
        for k in v:
            if k not in allowed:
                raise ValueError(f"Invalid caption param: {k}. Allowed: {allowed}")
        return v


class CaptionHighlightDecision(EditDecisionBase):
    """Highlight specific words in captions."""
    action: Literal[EditAction.CAPTION_HIGHLIGHT] = EditAction.CAPTION_HIGHLIGHT
    params: dict = Field(default_factory=dict)

    @field_validator("params")
    @classmethod
    def validate_highlight_params(cls, v):
        required = {"words", "style"}
        for k in required:
            if k not in v:
                raise ValueError(f"Missing required highlight param: {k}")
        if v.get("style") not in [s.value for s in CaptionStyle]:
            raise ValueError(f"Invalid highlight style: {v.get('style')}")
        return v


class TransitionDecision(EditDecisionBase):
    """Transition between clips."""
    action: Literal[EditAction.TRANSITION] = EditAction.TRANSITION
    duration: float = Field(default=0.4, gt=0, le=3, description="Transition duration")
    params: dict = Field(default_factory=dict)

    @field_validator("params")
    @classmethod
    def validate_transition_params(cls, v):
        required = {"type"}
        for k in required:
            if k not in v:
                raise ValueError(f"Missing required transition param: {k}")
        if v.get("type") not in [t.value for t in TransitionType]:
            raise ValueError(f"Invalid transition type: {v.get('type')}")
        allowed = {"type", "duration", "easing", "direction"}
        for k in v:
            if k not in allowed:
                raise ValueError(f"Invalid transition param: {k}. Allowed: {allowed}")
        return v


class MusicCueDecision(EditDecisionBase):
    """Music track cue."""
    action: Literal[EditAction.MUSIC_CUE] = EditAction.MUSIC_CUE
    params: dict = Field(default_factory=dict)

    @field_validator("params")
    @classmethod
    def validate_music_params(cls, v):
        required = {"track_id"}
        for k in required:
            if k not in v:
                raise ValueError(f"Missing required music param: {k}")
        allowed = {"track_id", "ducking_db", "fade_in", "fade_out", "start_offset", "beat_sync"}
        for k in v:
            if k not in allowed:
                raise ValueError(f"Invalid music param: {k}. Allowed: {allowed}")
        return v


class SFXDecision(EditDecisionBase):
    """Sound effect cue."""
    action: Literal[EditAction.SFX] = EditAction.SFX
    params: dict = Field(default_factory=dict)

    @field_validator("params")
    @classmethod
    def validate_sfx_params(cls, v):
        required = {"sfx_id"}
        for k in required:
            if k not in v:
                raise ValueError(f"Missing required sfx param: {k}")
        allowed = {"sfx_id", "volume_db", "pitch"}
        for k in v:
            if k not in allowed:
                raise ValueError(f"Invalid sfx param: {k}. Allowed: {allowed}")
        return v


class ColorDecision(EditDecisionBase):
    """Color grade/LUT cue."""
    action: Literal[EditAction.COLOR] = EditAction.COLOR
    params: dict = Field(default_factory=dict)

    @field_validator("params")
    @classmethod
    def validate_color_params(cls, v):
        allowed = {"lut", "exposure", "contrast", "saturation", "temperature", "tint"}
        for k in v:
            if k not in allowed:
                raise ValueError(f"Invalid color param: {k}. Allowed: {allowed}")
        return v


class SpeedDecision(EditDecisionBase):
    """Speed change (slow-mo, timelapse)."""
    action: Literal[EditAction.SPEED] = EditAction.SPEED
    params: dict = Field(default_factory=dict)

    @field_validator("params")
    @classmethod
    def validate_speed_params(cls, v):
        required = {"factor"}
        for k in required:
            if k not in v:
                raise ValueError(f"Missing required speed param: {k}")
        factor = v.get("factor")
        if factor is not None and (factor < 0.1 or factor > 10):
            raise ValueError("Speed factor must be between 0.1 and 10")
        return v


# Union of all decision types
EditDecision = (
    CutDecision
    | ZoomDecision
    | BRollDecision
    | CaptionDecision
    | CaptionHighlightDecision
    | TransitionDecision
    | MusicCueDecision
    | SFXDecision
    | ColorDecision
    | SpeedDecision
)


class EditDecisionList(BaseModel):
    """Complete list of edit decisions for a video."""
    decisions: list[EditDecision] = Field(default_factory=list)
    global_notes: str = Field(default="", description="Overall editing strategy notes")
    skill_pack: str | None = Field(default=None, description="Skill pack used")
    video_duration: float = Field(ge=0, description="Total video duration")

    @model_validator(mode="after")
    def validate_decisions(self) -> "EditDecisionList":
        """Validate decision list consistency."""
        # Sort by timestamp
        self.decisions.sort(key=lambda d: d.timestamp)

        # Check for overlapping cuts
        cut_decisions = [d for d in self.decisions if d.action == EditAction.CUT]
        for i, cut1 in enumerate(cut_decisions):
            end1 = cut1.timestamp + (cut1.duration or 0)
            for cut2 in cut_decisions[i+1:]:
                if cut2.timestamp < end1:
                    raise ValueError(f"Overlapping cuts at {cut1.timestamp}s and {cut2.timestamp}s")

        # Validate timestamps within video duration
        for d in self.decisions:
            end_time = d.timestamp + (d.duration or 0)
            if end_time > self.video_duration + 1.0:  # 1s tolerance
                raise ValueError(f"Decision at {d.timestamp}s extends beyond video duration")

        return self

    def get_decisions_by_type(self, action: EditAction) -> list[EditDecision]:
        """Filter decisions by action type."""
        return [d for d in self.decisions if d.action == action]

    def get_decisions_in_range(self, start: float, end: float) -> list[EditDecision]:
        """Get decisions within time range."""
        return [d for d in self.decisions if start <= d.timestamp < end]


class DecisionContext(BaseModel):
    """Context passed to LLM for decision making."""
    # Video info
    video_duration: float
    video_width: int
    video_height: int
    fps: float

    # Transcription
    transcript_text: str
    transcript_segments: list[dict]  # Simplified for prompt

    # Analysis results
    scenes: list[dict] | None = None
    faces: list[dict] | None = None
    beats: list[float] | None = None
    audio_quality: dict | None = None

    # Script alignment (if available)
    script_segments: list[dict] | None = None

    # Skill pack
    skill_pack_name: str
    skill_few_shots: list[dict]
    skill_defaults: dict

    # User preferences (learned)
    user_preferences: dict | None = None

    # Asset preferences
    asset_preferences: dict | None = None


class DecisionPrompt(BaseModel):
    """Structured prompt for LLM."""
    system: str
    user: str
    schema: dict  # JSON schema for structured output
    examples: list[dict] = Field(default_factory=list)


class ValidationResult(BaseModel):
    """Result of decision validation."""
    valid: bool
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    sanitized: EditDecisionList | None = None


@dataclass
class FewShotExample:
    """Single few-shot example for LLM."""
    context: str
    transcript: str
    decisions: list[dict]
    skill_pack: str


# JSON Schema for structured output (used in Ollama)
EDIT_DECISION_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "decisions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": [a.value for a in EditAction]},
                    "timestamp": {"type": "number", "minimum": 0},
                    "duration": {"type": "number", "minimum": 0},
                    "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                    "reason": {"type": "string"},
                    "params": {"type": "object"},
                    "metadata": {"type": "object"},
                },
                "required": ["action", "timestamp", "confidence", "reason"],
            },
        },
        "global_notes": {"type": "string"},
        "skill_pack": {"type": "string"},
        "video_duration": {"type": "number", "minimum": 0},
    },
    "required": ["decisions", "video_duration"],
}