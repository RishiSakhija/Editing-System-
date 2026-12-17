"""
AutoEdit Pro — Skill Pack Loader
Loads and validates skill packs from YAML files.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from autoedit.utils.logging import get_logger

logger = get_logger(__name__)


class SkillMetadata(BaseModel):
    """Skill pack metadata."""
    name: str
    version: str = "1.0"
    category: str = "general"
    source: str = "local"
    tags: list[str] = Field(default_factory=list)
    description: str = ""
    last_updated: str | None = None


class CaptionStyleDefaults(BaseModel):
    """Caption style defaults."""
    font_family: str = "Inter"
    font_weight: int = 600
    font_size_relative: float = 0.042
    color: str = "#FFFFFF"
    stroke_color: str = "#000000"
    stroke_width: int = 2
    position: str = "lower_third"
    animation: str = "word_by_word_fade"
    max_chars_per_line: int = 36
    line_spacing: float = 1.3


class MusicDefaults(BaseModel):
    """Music defaults."""
    genres: list[str] = Field(default_factory=lambda: ["ambient", "lofi"])
    moods: list[str] = Field(default_factory=lambda: ["focused", "calm"])
    bpm_range: list[int] = Field(default_factory=lambda: [75, 95])
    ducking_db: int = -18
    fade_in_sec: float = 1.5
    fade_out_sec: float = 2.0


class TransitionDefaults(BaseModel):
    """Transition defaults."""
    default: dict = Field(default_factory=lambda: {"type": "smooth_crossfade", "duration": 0.4})
    emphasis: dict = Field(default_factory=lambda: {"type": "zoom_punch", "duration": 0.6, "intensity": 1.25})
    broll_enter: dict = Field(default_factory=lambda: {"type": "whip_pan", "duration": 0.3})
    broll_exit: dict = Field(default_factory=lambda: {"type": "match_cut", "duration": 0.2})
    section_change: dict = Field(default_factory=lambda: {"type": "smooth_crossfade", "duration": 0.6})


class PacingDefaults(BaseModel):
    """Pacing defaults."""
    max_silence_keep: float = 0.4
    min_cut_interval: float = 1.5
    max_cut_interval: float = 10.0
    beat_sync_tolerance: float = 0.15
    preferred_cut_on: str = "downbeat"
    zoom_frequency: str = "moderate"


class ColorDefaults(BaseModel):
    """Color defaults."""
    lut: str | None = None
    exposure_match: bool = True
    skin_tone_protect: bool = True
    contrast_boost: float = 0.0
    saturation: float = 1.0


class EffectsDefaults(BaseModel):
    """Effects defaults."""
    zoom: dict = Field(default_factory=lambda: {"default_intensity": 1.15, "max_intensity": 1.5})
    punch_in: dict = Field(default_factory=lambda: {"intensity": 1.3, "duration": 0.5})
    lower_third: dict = Field(default_factory=lambda: {"enabled": True, "style": "minimal"})


class StyleDefaults(BaseModel):
    """Complete style defaults."""
    caption: CaptionStyleDefaults = Field(default_factory=CaptionStyleDefaults)
    music: MusicDefaults = Field(default_factory=MusicDefaults)
    transitions: TransitionDefaults = Field(default_factory=TransitionDefaults)
    pacing: PacingDefaults = Field(default_factory=PacingDefaults)
    color: ColorDefaults = Field(default_factory=ColorDefaults)
    effects: EffectsDefaults = Field(default_factory=EffectsDefaults)


class AssetPreferences(BaseModel):
    """Asset preferences."""
    broll_sources: list[str] = Field(default_factory=lambda: ["pexels", "pixabay", "unsplash"])
    broll_query_mapping: dict[str, list[str]] = Field(default_factory=dict)
    music_mood_mapping: dict[str, list[str]] = Field(default_factory=dict)
    sfx_preferences: dict = Field(default_factory=dict)


class LearningConfig(BaseModel):
    """Learning configuration."""
    few_shot_update_threshold: float = 0.15
    max_examples: int = 20
    preference_decay: float = 0.95
    embedder_model: str = "bge-small-en-v1.5"


class FewShotExample(BaseModel):
    """Single few-shot example."""
    context: str
    transcript: str
    decisions: list[dict] = Field(default_factory=list)


class SkillPack(BaseModel):
    """Complete skill pack."""
    metadata: SkillMetadata
    few_shots: list[FewShotExample] = Field(default_factory=list)
    style_defaults: StyleDefaults = Field(default_factory=StyleDefaults)
    asset_preferences: AssetPreferences = Field(default_factory=AssetPreferences)
    learning: LearningConfig = Field(default_factory=LearningConfig)

    def get_few_shots_for_prompt(self, k: int = 8) -> list[dict]:
        """Get few-shots formatted for prompt."""
        return [
            {
                "context": ex.context,
                "transcript": ex.transcript,
                "decisions": ex.decisions,
            }
            for ex in self.few_shots[:k]
        ]


def load_skill_pack(pack_path: Path) -> SkillPack:
    """
    Load skill pack from YAML file.

    Args:
        pack_path: Path to skill.yaml file

    Returns:
        Validated SkillPack
    """
    if not pack_path.exists():
        raise FileNotFoundError(f"Skill pack not found: {pack_path}")

    with open(pack_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if not data:
        raise ValueError(f"Empty skill pack: {pack_path}")

    # Handle legacy format
    if "metadata" not in data:
        data = {"metadata": data}

    try:
        return SkillPack(**data)
    except Exception as e:
        logger.error("skill_pack_load_failed", path=str(pack_path), error=str(e))
        raise


def discover_skill_packs(skills_dir: Path) -> dict[str, SkillPack]:
    """
    Discover all skill packs in directory.

    Args:
        skills_dir: Root skills directory

    Returns:
        Dict of pack_name -> SkillPack
    """
    packs = {}

    if not skills_dir.exists():
        return packs

    for pack_dir in skills_dir.iterdir():
        if not pack_dir.is_dir():
            continue

        skill_file = pack_dir / "skill.yaml"
        if not skill_file.exists():
            skill_file = pack_dir / "skill.yml"

        if skill_file.exists():
            try:
                pack = load_skill_pack(skill_file)
                packs[pack.metadata.name] = pack
                logger.info("skill_pack_discovered", name=pack.metadata.name, path=str(skill_file))
            except Exception as e:
                logger.warning("skill_pack_load_failed", dir=pack_dir.name, error=str(e))

    return packs


class SkillRegistry:
    """Registry for skill packs with caching."""

    def __init__(self, skills_dir: Path | None = None):
        from autoedit.config import get_settings
        settings = get_settings()
        self.skills_dir = skills_dir or settings.skills.directory
        self._packs: dict[str, SkillPack] = {}
        self._loaded = False

    def load_all(self) -> dict[str, SkillPack]:
        """Load all skill packs."""
        self._packs = discover_skill_packs(self.skills_dir)
        self._loaded = True
        return self._packs

    def get_pack(self, name: str) -> SkillPack | None:
        """Get skill pack by name."""
        if not self._loaded:
            self.load_all()
        return self._packs.get(name)

    def list_packs(self) -> dict[str, SkillPack]:
        """List all loaded packs."""
        if not self._loaded:
            self.load_all()
        return self._packs.copy()

    def reload(self) -> dict[str, SkillPack]:
        """Reload all packs."""
        self._packs = {}
        self._loaded = False
        return self.load_all()


# Global registry instance
_registry: SkillRegistry | None = None


def get_registry() -> SkillRegistry:
    """Get global skill registry."""
    global _registry
    if _registry is None:
        _registry = SkillRegistry()
    return _registry