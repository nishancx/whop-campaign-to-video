"""Step 3: pick an archetype and stop early when automation is not possible."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from .models import CampaignSpec

SUPPORTED = {"official_clip", "sound_edit"}


@dataclass
class RouteResult:
    archetype: str
    blockers: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.blockers


def route(spec: CampaignSpec) -> RouteResult:
    formats = set(spec.allowed_formats)
    if spec.ai_policy == "required":
        archetype = "ai_video"
    elif spec.sound_required:
        archetype = "sound_edit"
    elif formats and formats <= {"slideshow"}:
        archetype = "slideshow"
    elif spec.needs_app_access and "clipping" not in formats:
        archetype = "app_demo"
    elif "clipping" in formats or spec.footage_links:
        archetype = "official_clip"
    else:
        archetype = "unknown"

    result = RouteResult(archetype=archetype)
    if archetype not in SUPPORTED:
        result.blockers.append(f"archetype '{archetype}' is not supported in v1")
    if spec.non_english:
        result.blockers.append("non-English brief")
    if spec.needs_face and "clipping" not in formats:
        result.blockers.append("needs a person on camera")
    if spec.thin_brief:
        result.blockers.append("brief is too thin to follow safely")
    if archetype == "sound_edit":
        result.warnings.append("add the official sound inside the posting app; the file keeps its original audio")
    if archetype == "official_clip" and not spec.footage_links:
        result.warnings.append("no footage link found; supply footage with --footage")
    if spec.ai_policy == "banned":
        result.warnings.append("brief bans AI-generated video; use real footage only")
    return result
