"""House guidelines, turned into rules for one video by the plan step.

The guidelines live in a JSON file (`guidelines/default.json`, or your own with `--guidelines`). They are
read ONCE, in the plan step. The plan step resolves them with the brief into `Rules`, and the rules are
stored in the plan. Sourcing, the montage and the build only follow the plan: none of them decides policy.
To change how videos are made, edit the guidelines.
"""

from __future__ import annotations

import copy
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .models import CampaignSpec
from .sourcing import matching_themes

log = logging.getLogger(__name__)

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "guidelines" / "default.json"
SECTIONS = ("source", "story", "layout", "captions", "audio", "quality")
PROFILES = ("story_montage", "clip")
SHAPES = ("native", "crop", "blur")


class GuidelineError(Exception):
    """Raised when a guidelines file cannot be used."""


def _merge(base: Dict[str, Any], over: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for section, values in over.items():
        if section in SECTIONS and isinstance(values, dict):
            out.setdefault(section, {}).update(copy.deepcopy(values))
    return out


@dataclass
class Rules:
    """The guidelines as they apply to one video. Stored in the plan."""

    profile: str = "clip"
    source: Dict[str, Any] = field(default_factory=dict)
    story: Dict[str, Any] = field(default_factory=dict)
    layout: Dict[str, Any] = field(default_factory=dict)
    captions: Dict[str, Any] = field(default_factory=dict)
    audio: Dict[str, Any] = field(default_factory=dict)
    quality: Dict[str, Any] = field(default_factory=dict)
    applied: List[str] = field(default_factory=list)  # plain-language list of what was applied, for the checklist

    def to_dict(self) -> Dict[str, Any]:
        return {
            "profile": self.profile, "source": self.source, "story": self.story, "layout": self.layout,
            "captions": self.captions, "audio": self.audio, "quality": self.quality, "applied": self.applied,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Rules":
        return cls(**{k: data.get(k, getattr(cls(), k)) for k in ("profile", "source", "story", "layout", "captions", "audio", "quality", "applied")})

    @property
    def single_title(self) -> bool:
        return bool(self.source.get("single_title"))

    @property
    def min_height(self) -> int:
        return int(self.source.get("min_height") or 0)


def load(path: Optional[Path] = None) -> Dict[str, Any]:
    """Read and check a guidelines file."""
    target = Path(path) if path else DEFAULT_PATH
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise GuidelineError(f"cannot read the guidelines {target}: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("all", {}), dict) or not isinstance(data.get("profiles", {}), dict):
        raise GuidelineError(f"{target} must have an 'all' section and a 'profiles' section")
    for name, profile in data.get("profiles", {}).items():
        if name not in PROFILES:
            raise GuidelineError(f"{target}: unknown profile '{name}' (use {', '.join(PROFILES)})")
        unknown = [k for k in profile if k not in SECTIONS and k != "applies_to"]
        if unknown:
            raise GuidelineError(f"{target}: unknown section(s) in profile '{name}': {', '.join(unknown)}")
    unknown = [k for k in data.get("all", {}) if k not in SECTIONS]
    if unknown:
        raise GuidelineError(f"{target}: unknown section(s) in 'all': {', '.join(unknown)}")
    shape = data.get("all", {}).get("layout", {}).get("shape")
    if shape is not None and shape not in SHAPES:
        raise GuidelineError(f"{target}: layout shape must be one of {', '.join(SHAPES)}")
    return data


def profile_for(spec: CampaignSpec, archetype: str, story_wanted: bool) -> str:
    return "story_montage" if story_wanted and archetype == "sound_edit" else "clip"


def resolve(spec: CampaignSpec, archetype: str, story_wanted: bool, guidelines: Optional[Dict[str, Any]] = None) -> Rules:
    """The rules for one video: the guidelines for its profile, adjusted by what the brief says."""
    data = guidelines if guidelines is not None else load()
    name = profile_for(spec, archetype, story_wanted)
    merged = _merge(data.get("all", {}), data.get("profiles", {}).get(name, {}))
    rules = Rules(name, **{s: merged.get(s, {}) for s in SECTIONS})
    if spec.real_footage_required:
        rules.source["real_footage_only"] = True
    if spec.provided_footage_only or spec.official_footage_only:
        rules.source["search"] = False
    if spec.no_black_bars:
        rules.layout["trim_black_bars"] = True
    moods = rules.source.pop("mood_words", {})
    words = [w for theme in matching_themes(spec) for w in moods.get(theme["name"], [])]
    if words:
        rules.source["require_mood_words"] = list(dict.fromkeys(words))
    src, lay, cap = rules.source, rules.layout, rules.captions
    if spec.aspect == "9:16":
        lay["shape"] = "crop"  # the brief beats the house rule; the picture fills the frame, still with no blur
        rules.applied.append("the brief asks for 9:16, so the picture is cropped to fill it (the brief beats the house rule)")
    if src.get("english_us_only"):
        rules.applied.append("English-language, American content first; other languages are skipped")
    if src.get("real_footage_only"):
        rules.applied.append("real footage only; nothing is generated")
    if src.get("min_height"):
        low = src.get("fallback_min_height", src["min_height"])
        rules.applied.append(f"source at least {src['min_height']}p" + (f" (down to {low}p only if nothing better exists)" if low < src["min_height"] else ", with no lower fallback"))
    if src.get("no_burned_subtitles"):
        rules.applied.append("no source with subtitles burned into the picture")
    if src.get("require_mood_words"):
        rules.applied.append("the source must say it shows the brief's mood (for example sad or goodbye scenes), not fights or action")
    if src.get("no_watermarks"):
        rules.applied.append("no source with a logo or watermark in a corner")
    if src.get("single_title"):
        rules.applied.append("all shots from one single movie or TV series, so the video tells one story")
    if rules.story.get("shots"):
        rules.applied.append(f"story of {rules.story['shots']} shots in time order ({' > '.join(dict.fromkeys(rules.story.get('arc', [])))})")
    if lay.get("shape") == "native" and not lay.get("blur"):
        rules.applied.append("original picture shape kept (16:9 stays 16:9), no blur on wide footage")
    if cap.get("inside_picture"):
        rules.applied.append("hook and captions are inside the picture")
    if cap.get("by_line"):
        rules.applied.append("a caption never holds words from two lyric lines")
    if rules.audio.get("end_after_sung_line"):
        rules.applied.append("the video ends after a sung line, never in the middle of one")
    return rules
