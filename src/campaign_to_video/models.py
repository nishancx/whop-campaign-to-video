"""Data models shared by every pipeline step."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any, Dict, List, Optional


def _from_dict(cls, data: Dict[str, Any]):
    names = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in data.items() if k in names})


@dataclass
class CampaignSpec:
    """Facts extracted from a campaign. Unknown values stay None or empty."""

    campaign_id: str = ""
    name: str = ""
    url: str = ""
    # money (US dollars)
    cpm: Optional[float] = None
    min_payout: Optional[float] = None
    max_payout: Optional[float] = None
    # format
    platforms: List[str] = field(default_factory=list)
    allowed_formats: List[str] = field(default_factory=list)
    min_len: Optional[float] = None
    max_len: Optional[float] = None
    # source
    footage_links: List[str] = field(default_factory=list)
    ai_policy: Optional[str] = None  # "banned" | "allowed" | "required" | None
    sound_required: bool = False
    # caption
    required_text: List[str] = field(default_factory=list)
    required_hashtags: List[str] = field(default_factory=list)
    disclosure: List[str] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)
    banned_words: List[str] = field(default_factory=list)
    hashtags_last: bool = False  # caption must end with the required hashtags
    disclosure_any: bool = False  # the brief lists alternatives: use one of the disclosure tags
    disclosure_own_line: bool = False  # the disclosure tag must stand alone on its own line
    no_other_hashtags: bool = False  # nothing but the disclosure tag may be a hashtag
    # The caption text (not tags) must mention at least one of these, e.g. the brand or product.
    caption_keywords: List[str] = field(default_factory=list)
    # The caption must name every one of these, e.g. "identify the artist as X and the song as Y".
    caption_all: List[str] = field(default_factory=list)
    # Example captions from the brief, used when the footage gives us nothing to say.
    caption_examples: List[str] = field(default_factory=list)
    # The provided clips already carry on-screen text, so extra overlays would clash.
    footage_has_text: bool = False
    # content rules
    no_ai_voice: bool = False
    english_only: bool = False
    official_footage_only: bool = False
    real_footage_required: bool = False  # the brief wants real footage: no AI-generated video
    provided_footage_only: bool = False  # the brief says footage must come from what it provides
    rejection_rules: List[str] = field(default_factory=list)  # human-review items, not machine-checkable
    manual_requirements: List[str] = field(default_factory=list)  # things only a person can do or confirm
    aspect: str = ""  # picture shape the brief demands, such as "9:16"; it beats the house guidelines
    cta_lines: List[str] = field(default_factory=list)  # calls to action the brief gives, to rotate between
    cta_on_screen: bool = False  # the call to action must also be in the picture
    title_required: bool = False  # every clip needs an on-screen title
    cast: Dict[str, str] = field(default_factory=dict)  # cast member name -> handle to tag
    cast_tag_required: bool = False
    no_black_bars: bool = False  # the brief bans footage with black bars
    watermark_required: bool = False  # a brand logo or watermark must stay visible
    watermark_file: str = ""  # asset name the brief gives, such as cnpl_icon.png
    watermark_position: str = ""  # corner the brief asks for, if any
    # context for reach planning
    description: str = ""  # first part of the campaign description
    categories: List[str] = field(default_factory=list)  # the platform's own category names
    target_regions: List[str] = field(default_factory=list)  # country codes the brief names, such as US, CA
    # audience
    language: str = "en"
    tier1_percent: Optional[float] = None
    engagement_floor: Optional[float] = None
    # hooks
    hook_rules: List[str] = field(default_factory=list)
    hook_examples: List[str] = field(default_factory=list)  # quoted sample hooks from the brief
    # flags
    needs_face: bool = False
    needs_app_access: bool = False
    non_english: bool = False
    thin_brief: bool = False
    brief_restricted: bool = False  # the reference documents and rules were hidden (not logged in)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CampaignSpec":
        return _from_dict(cls, data)


@dataclass
class VideoPlan:
    """Decisions made before any pixel is rendered."""

    archetype: str = ""
    start: float = 0.0
    end: float = 0.0
    hook_text: str = ""
    cta: str = ""  # call to action shown in the picture
    hook_variants: List[str] = field(default_factory=list)
    caption_body: str = ""
    caption: str = ""
    layout: str = "auto"  # decided by the plan step: "native" | "crop" | "blur" ("auto" only before it runs)
    canvas: Optional[List[int]] = None  # [width, height] of the output picture, decided by the plan step
    rules: Dict[str, Any] = field(default_factory=dict)  # the guidelines resolved for this video (see guidelines.py)
    story: Optional[Dict[str, Any]] = None  # the one movie or series the shots come from, and the beats
    overlays: bool = True  # draw our hook and captions; off when the footage already has text
    watermark: Optional[Dict[str, Any]] = None  # file, position, scale, opacity of the logo applied
    retention: Optional[Dict[str, Any]] = None  # dead-air cuts and zoom changes applied
    extra_hashtags: List[str] = field(default_factory=list)  # reach tags we added after the required ones
    source: str = "deterministic"  # "deterministic" | "llm"
    llm_provider: str = ""  # which provider wrote the plan: "qwen" or "claude"
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "VideoPlan":
        return _from_dict(cls, data)


@dataclass
class Segment:
    """One transcript segment, optionally with word timings."""

    start: float
    end: float
    text: str
    words: List[Dict[str, Any]] = field(default_factory=list)
    no_speech_prob: float = 0.0  # Whisper's chance that this segment is not speech
    avg_logprob: float = 0.0  # Whisper's confidence; very low values are usually music or noise
