"""Step 7: check the finished video and caption against the campaign rules."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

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


def _looks_non_english(text: str) -> bool:
    words = re.findall(r"[A-Za-z']+", text.lower())
    if len(words) < 8:
        return False
    common = {"the", "and", "to", "of", "a", "in", "is", "for", "you", "that", "it", "this", "was"}
    return sum(1 for w in words if w in common) / len(words) < 0.06


def manual_review(spec: CampaignSpec, watermark_applied: bool = False) -> List[str]:
    """Rules a script cannot verify. A person must confirm them before posting."""
    items: List[str] = []
    if spec.official_footage_only:
        items.append("Confirm the source file came from the approved footage folder")
    if spec.real_footage_required:
        items.append("Confirm the footage is real, not AI-generated (the brief asks for real footage; the tool cannot tell by looking)")
    if spec.no_ai_voice:
        items.append("Confirm there is no AI voice or narration")
    if spec.tier1_percent:
        items.append(f"Post from an account with {spec.tier1_percent:g}%+ Tier 1 audience")
    if spec.engagement_floor:
        items.append(f"Keep likes visible and engagement at {spec.engagement_floor:g}%+")
    items += [
        f"Do: {req}"
        for req in spec.manual_requirements
        if not (watermark_applied and "watermark" in req.lower())  # the pipeline already applied it
    ]
    if watermark_applied and spec.watermark_required:
        items.append("Check the logo stays clear of the action (the brief may say not to cover key moments)")
    items += [f"Avoid: {rule}" for rule in spec.rejection_rules]
    return items


def run_checks(
    spec: CampaignSpec,
    plan: VideoPlan,
    info: Dict[str, float],
    spoken_text: str = "",
    language: str = "",
    video_path: Optional[Path] = None,
) -> List[Check]:
    checks: List[Check] = []
    duration = info.get("duration", 0.0)
    if spec.min_len is not None:
        checks.append(Check("min_length", duration >= spec.min_len - TOLERANCE, f"{duration:.1f}s vs min {spec.min_len}s"))
    if spec.max_len is not None:
        checks.append(Check("max_length", duration <= spec.max_len + TOLERANCE, f"{duration:.1f}s vs max {spec.max_len}s"))

    w, h = info.get("width", 0), info.get("height", 0)
    if plan.layout == "native":
        # The plan chose to keep the picture's own shape (the guidelines say so), so the check is that it did.
        want = plan.canvas or [w, h]
        checks.append(Check("original_shape_kept", bool(h) and [int(w), int(h)] == [int(want[0]), int(want[1])], f"{w}x{h}, kept as the plan says"))
    else:
        checks.append(Check("aspect_9_16", bool(h) and abs(w / h - 9 / 16) < 0.01, f"{w}x{h}"))
    if spec.cta_lines:
        checks.append(Check("cta_in_caption", any(c.lower() in plan.caption.lower() for c in spec.cta_lines), "one of the brief's calls to action"))
    if spec.cta_on_screen:
        checks.append(Check("cta_on_screen", bool(plan.cta) and plan.overlays, plan.cta or "no call to action in the picture"))
    if spec.cast_tag_required:
        tagged = [h for h in spec.cast.values() if h.lower() in plan.caption.lower()]
        checks.append(Check("cast_member_tagged", bool(tagged), tagged[0] if tagged else "name who is in the clip with --cast"))
    rules = plan.rules or {}
    if rules.get("source", {}).get("single_title"):
        story = plan.story or {}
        ok = bool(story.get("work")) and bool(story.get("source_matches_work"))
        detail = f"all shots from {story.get('kind', 'one title')}: {story['work']}" if ok else "no single movie or series is named in the plan"
        checks.append(Check("story_from_one_title", ok, detail))
    if rules.get("layout") and rules["layout"].get("blur") is False and plan.layout == "blur":
        checks.append(Check("no_blur", False, "the guidelines forbid blur, but the layout is blur"))
    if plan.overlays:
        checks.append(Check("hook_text_in_first_3s", bool(plan.hook_text.strip()), plan.hook_text[:60]))
    else:
        checks.append(Check("hook_text_in_first_3s", True, "hook is the text already in the footage; not verified"))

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
    # Lookarounds, not \b, so banned hashtags such as "#Ad" match too.
    hits = [b for b in spec.banned_words if re.search(rf"(?<!\w){re.escape(b)}(?!\w)", visible, re.I)]
    checks.append(Check("banned_words", not hits, ", ".join(hits) or "none"))
    checks.append(Check("caption_length", len(caption) <= MAX_CAPTION, f"{len(caption)} chars"))
    if plan.extra_hashtags:
        # Reach tags must stay inside the hashtag budget unless the brief itself asks for more.
        total = len(re.findall(r"#\w+", caption))
        required = len(spec.disclosure) + len(spec.required_hashtags)
        limit = max(5, required)
        checks.append(Check("hashtag_budget", total <= limit, f"{total} hashtags (limit {limit})"))

    if spec.brief_restricted:
        checks.append(
            Check("brief_complete", False, "the brief's reference documents and rules were hidden: log in and run again")
        )
    ret = plan.retention
    if ret:
        longest = float(ret.get("max_unchanged_seconds", 0.0))
        checks.append(Check("picture_changes_every_3s", round(longest, 1) <= 3.0, f"longest unchanged shot {longest:.1f}s"))
    if spec.watermark_required:
        wm = plan.watermark
        if wm:
            checks.append(Check("watermark", True, f"{wm.get('file')} at {wm.get('position')}, whole clip"))
        else:
            name = spec.watermark_file or "the brand logo"
            checks.append(Check("watermark", False, f"required ({name}) but none supplied; pass --watermark"))
    if spec.no_black_bars and video_path is not None and plan.layout != "blur":
        # A blur fill has no black bars by design. Otherwise look at the output.
        from .build import detect_content_crop

        bars = detect_content_crop(video_path, 0.0, duration, int(w), int(h))
        checks.append(Check("no_black_bars", bars is None, "none found" if bars is None else f"content box {bars[0]}x{bars[1]}"))
    if spec.disclosure_own_line and spec.disclosure:
        own = [ln.strip() for ln in caption.splitlines() if ln.strip() in spec.disclosure]
        checks.append(Check("disclosure_own_line", bool(own), "found alone on a line" if own else "not on its own line"))
    if spec.no_other_hashtags:
        extra = [h for h in re.findall(r"#\w+", caption) if h.lower() not in {d.lower() for d in spec.disclosure}]
        checks.append(Check("no_other_hashtags", not extra, ", ".join(extra) or "only the disclosure tag"))
    if spec.caption_all:
        absent = [n for n in spec.caption_all if n.lower() not in caption.lower()]
        checks.append(Check("caption_names", not absent, "all named" if not absent else "caption is missing: " + "; ".join(absent)))
    if spec.caption_keywords:
        plain = re.sub(r"@\w[\w.]*", " ", caption).lower()
        found = [k for k in spec.caption_keywords if k.lower() in plain]
        checks.append(
            Check(
                "caption_relevance",
                bool(found),
                f"mentions {found[0]!r}" if found else "caption names none of: " + ", ".join(spec.caption_keywords),
            )
        )
    if spec.hashtags_last and spec.required_hashtags:
        last = caption.strip().split()[-1] if caption.strip() else ""
        checks.append(Check("hashtags_last", last.startswith("#"), f"caption ends with {last!r}"))
    if spec.english_only:
        if language:
            checks.append(Check("english_only", language == "en", f"speech language: {language}"))
        elif spoken_text.strip():
            checks.append(Check("english_only", not _looks_non_english(spoken_text), "checked transcript"))
        else:
            checks.append(Check("english_only", True, "no transcript; not verified"))
    return checks


def summarise(
    checks: List[Check], spec: Optional[CampaignSpec] = None, plan: Optional[VideoPlan] = None
) -> Dict[str, object]:
    report: Dict[str, object] = {"passed": all(c.ok for c in checks), "checks": [asdict(c) for c in checks]}
    applied = bool(plan and plan.watermark)
    report["manual_review"] = manual_review(spec, applied) if spec else []
    return report
