"""
AutoEdit Pro — Skill Registry
Registry for skill packs with caching and discovery.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from autoedit.config import get_settings
from autoedit.skills.loader import SkillPack, SkillRegistry as BaseSkillRegistry, get_registry as base_get_registry
from autoedit.utils.logging import get_logger

logger = get_logger(__name__)


class SkillRegistry(BaseSkillRegistry):
    """Extended skill registry with additional features."""

    def __init__(self, skills_dir: Path | None = None):
        super().__init__(skills_dir)
        self._remote_index: dict[str, Any] = {}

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

    def get_packs_by_category(self, category: str) -> list[SkillPack]:
        """Get all packs in a category."""
        packs = self.list_packs()
        return [p for p in packs.values() if p.metadata.category == category]

    def get_packs_by_tag(self, tag: str) -> list[SkillPack]:
        """Get all packs with a specific tag."""
        packs = self.list_packs()
        return [p for p in packs.values() if tag in p.metadata.tags]

    def register_remote_pack(self, name: str, metadata: dict[str, Any], download_url: str) -> None:
        """Register a remote pack for later download."""
        self._remote_index[name] = {
            "metadata": metadata,
            "download_url": download_url,
        }

    def list_remote_packs(self) -> dict[str, dict[str, Any]]:
        """List available remote packs."""
        return self._remote_index.copy()


def get_registry() -> SkillRegistry:
    """Get global skill registry (extended)."""
    return base_get_registry()