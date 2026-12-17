"""
AutoEdit Pro — Decision Validator
Validates and sanitizes LLM edit decisions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from autoedit.decision.edit_schema import (
    EditDecision,
    EditDecisionList,
    EditAction,
    ValidationResult,
    ZoomTrigger,
    TransitionType,
    CaptionStyle,
)
from autoedit.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class ValidationConfig:
    """Validation configuration."""
    max_zoom_intensity: float = 2.0
    max_broll_duration: float = 15.0
    min_cut_interval: float = 0.3
    max_decisions_per_minute: int = 30
    allow_overlapping_broll: bool = False
    require_reason: bool = True
    min_confidence: float = 0.3


class DecisionValidator:
    """Validates and sanitizes edit decisions."""

    def __init__(self, config: ValidationConfig | None = None):
        self.config = config or ValidationConfig()

    def validate(self, decisions: EditDecisionList, video_duration: float) -> ValidationResult:
        """
        Validate complete decision list.

        Returns:
            ValidationResult with errors, warnings, and sanitized decisions
        """
        errors = []
        warnings = []
        sanitized_decisions = []

        # 1. Basic structure checks
        errors.extend(self._check_structure(decisions, video_duration))

        # 2. Per-decision validation
        for i, decision in enumerate(decisions.decisions):
            dec_errors, dec_warnings, sanitized = self._validate_decision(decision, video_duration, i)
            errors.extend(dec_errors)
            warnings.extend(dec_warnings)
            if sanitized:
                sanitized_decisions.append(sanitized)
            else:
                sanitized_decisions.append(decision)

        # 3. Cross-decision validation
        cross_errors, cross_warnings = self._validate_cross_decisions(sanitized_decisions, video_duration)
        errors.extend(cross_errors)
        warnings.extend(cross_warnings)

        # 4. Rate limiting
        rate_warnings = self._check_rate_limits(sanitized_decisions, video_duration)
        warnings.extend(rate_warnings)

        # 5. Final sanitization
        final_decisions = self._final_sanitize(sanitized_decisions, video_duration)

        # Create sanitized list
        sanitized_list = None
        if not errors:
            sanitized_list = EditDecisionList(
                decisions=final_decisions,
                global_notes=decisions.global_notes,
                skill_pack=decisions.skill_pack,
                video_duration=video_duration,
            )

        return ValidationResult(
            valid=len(errors) == 0,
            errors=errors,
            warnings=warnings,
            sanitized=sanitized_list,
        )

    def _check_structure(self, decisions: EditDecisionList, video_duration: float) -> list[str]:
        """Check overall structure."""
        errors = []

        if not decisions.decisions:
            errors.append("No decisions provided")

        if decisions.video_duration <= 0:
            errors.append("Video duration must be positive")

        if abs(decisions.video_duration - video_duration) > 1.0:
            errors.append(f"Decision list duration ({decisions.video_duration:.1f}s) doesn't match video ({video_duration:.1f}s)")

        return errors

    def _validate_decision(
        self,
        decision: EditDecision,
        video_duration: float,
        index: int,
    ) -> tuple[list[str], list[str], EditDecision | None]:
        """Validate a single decision."""
        errors = []
        warnings = []
        sanitized = decision.model_copy()

        prefix = f"Decision {index} ({decision.action.value})"

        # Timestamp validation
        if decision.timestamp < 0:
            errors.append(f"{prefix}: Negative timestamp {decision.timestamp}")
        elif decision.timestamp > video_duration:
            errors.append(f"{prefix}: Timestamp {decision.timestamp:.1f}s exceeds video duration {video_duration:.1f}s")

        # Duration validation
        if decision.duration is not None:
            if decision.duration <= 0:
                errors.append(f"{prefix}: Non-positive duration {decision.duration}")
            end_time = decision.timestamp + decision.duration
            if end_time > video_duration + 0.5:
                warnings.append(f"{prefix}: End time {end_time:.1f}s near/exceeds video duration")

        # Confidence
        if decision.confidence < self.config.min_confidence:
            warnings.append(f"{prefix}: Low confidence {decision.confidence:.2f}")

        # Reason
        if self.config.require_reason and not decision.reason.strip():
            errors.append(f"{prefix}: Missing reason")

        # Action-specific validation
        if decision.action == EditAction.ZOOM:
            errors.extend(self._validate_zoom(decision, prefix, sanitized))
        elif decision.action == EditAction.BROLL:
            errors.extend(self._validate_broll(decision, prefix, sanitized))
        elif decision.action == EditAction.CUT:
            errors.extend(self._validate_cut(decision, prefix, sanitized))
        elif decision.action == EditAction.TRANSITION:
            errors.extend(self._validate_transition(decision, prefix, sanitized))
        elif decision.action == EditAction.CAPTION_HIGHLIGHT:
            errors.extend(self._validate_highlight(decision, prefix, sanitized))
        elif decision.action == EditAction.MUSIC_CUE:
            errors.extend(self._validate_music(decision, prefix, sanitized))

        return errors, warnings, sanitized if not errors else None

    def _validate_zoom(self, decision: EditDecision, prefix: str, sanitized: EditDecision) -> list[str]:
        """Validate zoom decision."""
        errors = []
        intensity = decision.params.get("intensity", 1.0)

        if intensity > self.config.max_zoom_intensity:
            errors.append(f"{prefix}: Zoom intensity {intensity:.1f}x exceeds max {self.config.max_zoom_intensity}x")
            sanitized.params["intensity"] = self.config.max_zoom_intensity

        if intensity < 1.0:
            errors.append(f"{prefix}: Zoom intensity must be >= 1.0")

        trigger = decision.params.get("trigger")
        if trigger and trigger not in [t.value for t in ZoomTrigger]:
            warnings.append(f"{prefix}: Unknown zoom trigger '{trigger}'")

        return errors

    def _validate_broll(self, decision: EditDecision, prefix: str, sanitized: EditDecision) -> list[str]:
        """Validate B-roll decision."""
        errors = []

        if "query" not in decision.params:
            errors.append(f"{prefix}: Missing required 'query' parameter")
        elif not decision.params["query"].strip():
            errors.append(f"{prefix}: Empty B-roll query")

        duration = decision.duration or 0
        if duration > self.config.max_broll_duration:
            errors.append(f"{prefix}: B-roll duration {duration:.1f}s exceeds max {self.config.max_broll_duration}s")
            sanitized.duration = self.config.max_broll_duration

        return errors

    def _validate_cut(self, decision: EditDecision, prefix: str, sanitized: EditDecision) -> list[str]:
        """Validate cut decision."""
        errors = []

        if decision.duration is None or decision.duration <= 0:
            errors.append(f"{prefix}: Cut requires positive duration")

        keep = decision.params.get("keep_duration", 0)
        if keep < 0:
            errors.append(f"{prefix}: keep_duration cannot be negative")
            sanitized.params["keep_duration"] = 0

        return errors

    def _validate_transition(self, decision: EditDecision, prefix: str, sanitized: EditDecision) -> list[str]:
        """Validate transition decision."""
        errors = []

        ttype = decision.params.get("type")
        if not ttype:
            errors.append(f"{prefix}: Missing transition type")
        elif ttype not in [t.value for t in TransitionType]:
            errors.append(f"{prefix}: Invalid transition type '{ttype}'")

        return errors

    def _validate_highlight(self, decision: EditDecision, prefix: str, sanitized: EditDecision) -> list[str]:
        """Validate caption highlight decision."""
        errors = []

        words = decision.params.get("words")
        if not words:
            errors.append(f"{prefix}: Missing 'words' to highlight")
        elif isinstance(words, str):
            if not words.strip():
                errors.append(f"{prefix}: Empty highlight words")
        elif isinstance(words, list):
            if not words:
                errors.append(f"{prefix}: Empty highlight words list")

        style = decision.params.get("style")
        if style and style not in [s.value for s in CaptionStyle]:
            warnings.append(f"{prefix}: Unknown highlight style '{style}'")

        return errors

    def _validate_music(self, decision: EditDecision, prefix: str, sanitized: EditDecision) -> list[str]:
        """Validate music cue decision."""
        errors = []

        if "track_id" not in decision.params:
            errors.append(f"{prefix}: Missing 'track_id'")

        ducking = decision.params.get("ducking_db", -18)
        if ducking > 0:
            warnings.append(f"{prefix}: Positive ducking ({ducking}dB) will boost music over speech")

        return errors

    def _validate_cross_decisions(
        self,
        decisions: list[EditDecision],
        video_duration: float,
    ) -> tuple[list[str], list[str]]:
        """Validate decisions against each other."""
        errors = []
        warnings = []

        # Check for overlapping cuts
        cuts = [d for d in decisions if d.action == EditAction.CUT]
        for i, cut1 in enumerate(cuts):
            end1 = cut1.timestamp + (cut1.duration or 0)
            for cut2 in cuts[i+1:]:
                if cut2.timestamp < end1:
                    overlap = end1 - cut2.timestamp
                    errors.append(f"Overlapping cuts: {cut1.timestamp:.1f}s-{end1:.1f}s and {cut2.timestamp:.1f}s (overlap {overlap:.1f}s)")

        # Check for too many decisions at same timestamp
        timestamp_counts: dict[float, int] = {}
        for d in decisions:
            ts = round(d.timestamp, 1)
            timestamp_counts[ts] = timestamp_counts.get(ts, 0) + 1

        for ts, count in timestamp_counts.items():
            if count > 5:
                warnings.append(f"Many decisions ({count}) at timestamp {ts}s")

        # Check for conflicting zooms and cuts
        for cut in cuts:
            cut_end = cut.timestamp + (cut.duration or 0)
            for zoom in [d for d in decisions if d.action == EditAction.ZOOM]:
                if cut.timestamp <= zoom.timestamp < cut_end:
                    warnings.append(f"Zoom at {zoom.timestamp:.1f}s inside cut region {cut.timestamp:.1f}s-{cut_end:.1f}s")

        return errors, warnings

    def _check_rate_limits(
        self,
        decisions: list[EditDecision],
        video_duration: float,
    ) -> list[str]:
        """Check decision rate limits."""
        warnings = []

        if video_duration <= 0:
            return warnings

        decisions_per_min = len(decisions) / (video_duration / 60)
        if decisions_per_min > self.config.max_decisions_per_minute:
            warnings.append(f"High decision rate: {decisions_per_min:.1f}/min (max {self.config.max_decisions_per_minute})")

        # Check cut density
        cuts = [d for d in decisions if d.action == EditAction.CUT]
        if len(cuts) > video_duration / self.config.min_cut_interval:
            warnings.append(f"Very frequent cuts: {len(cuts)} cuts in {video_duration:.1f}s")

        return warnings

    def _final_sanitize(
        self,
        decisions: list[EditDecision],
        video_duration: float,
    ) -> list[EditDecision]:
        """Final sanitization pass."""
        sanitized = []

        for d in decisions:
            # Clamp timestamp
            d.timestamp = max(0, min(d.timestamp, video_duration))

            # Clamp duration
            if d.duration is not None:
                max_dur = video_duration - d.timestamp
                d.duration = max(0.1, min(d.duration, max_dur))

            # Clamp confidence
            d.confidence = max(0, min(1, d.confidence))

            # Clamp zoom intensity
            if d.action == EditAction.ZOOM:
                intensity = d.params.get("intensity", 1.0)
                d.params["intensity"] = max(1.0, min(self.config.max_zoom_intensity, intensity))

            sanitized.append(d)

        # Sort by timestamp
        sanitized.sort(key=lambda x: x.timestamp)

        return sanitized


def validate_decisions(
    decisions: EditDecisionList,
    video_duration: float,
    config: ValidationConfig | None = None,
) -> ValidationResult:
    """
    Convenience function to validate decisions.

    Args:
        decisions: EditDecisionList to validate
        video_duration: Actual video duration
        config: Optional validation config

    Returns:
        ValidationResult
    """
    validator = DecisionValidator(config)
    return validator.validate(decisions, video_duration)