"""Step 7: check the finished video and caption against the campaign rules."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Dict, List

from .models import CampaignSpec, VideoPlan

MAX_CAPTION = 2200
TOLERANCE = 0.6


@dataclass
class Check:
    name: str
    ok: bool
    detail: str = ""


def _has(text: str, needle: str) -> bool:
    return needle.lower() in text.lower()


def run_checks(spec: CampaignSpec, plan: VideoPlan, info: Dict[str, float]) -> List[Check]:
    checks: List[Check] = []
    duration = info.get("duration", 0.0)
    if spec.min_len is not None:
        checks.append(Check("min_length", duration >= spec.min_len - TOLERANCE, f"{duration:.1f}s vs min {spec.min_len}s"))
    if spec.max_len is not None:
        checks.append(Check("max_length", duration <= spec.max_len + TOLERANCE, f"{duration:.1f}s vs max {spec.max_len}s"))

    w, h = info.get("width", 0), info.get("height", 0)
    checks.append(Check("aspect_9_16", bool(h) and abs(w / h - 9 / 16) < 0.01, f"{w}x{h}"))
    checks.append(Check("hook_text_in_first_3s", bool(plan.hook_text.strip()), plan.hook_text[:60]))

    caption = plan.caption
    if spec.required_text:
        found = [t for t in spec.required_text if _has(caption, t)]
        checks.append(Check("required_caption_text", bool(found), f"found {len(found)} of {len(spec.required_text)}"))
    missing_tags = [t for t in spec.required_hashtags if not _has(caption, t)]
    checks.append(Check("required_hashtags", not missing_tags, ", ".join(missing_tags) or "all present"))
    if spec.disclosure:
        found = [t for t in spec.disclosure if _has(caption, t)]
        checks.append(Check("disclosure", bool(found), ", ".join(found) or "missing"))
    missing_mentions = [t for t in spec.tags if not _has(caption, "@" + t)]
    checks.append(Check("tag_mentions", not missing_mentions, ", ".join(missing_mentions) or "all present"))

    visible = f"{caption} {plan.hook_text}"
    hits = [b for b in spec.banned_words if re.search(rf"\b{re.escape(b)}\b", visible, re.I)]
    checks.append(Check("banned_words", not hits, ", ".join(hits) or "none"))
    checks.append(Check("caption_length", len(caption) <= MAX_CAPTION, f"{len(caption)} chars"))
    return checks


def summarise(checks: List[Check]) -> Dict[str, object]:
    return {"passed": all(c.ok for c in checks), "checks": [asdict(c) for c in checks]}
