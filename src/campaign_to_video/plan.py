"""Step 5: choose the moment, the hook and the caption."""

from __future__ import annotations

import dataclasses
import json
import logging
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from . import build, energy, guidelines, sourcing
from .llm import LLMClient, LLMError, ask_json, parse_json_object
from .models import CampaignSpec, Segment, VideoPlan

log = logging.getLogger(__name__)

HOOK_WORDS = {
    "never", "nobody", "secret", "why", "how", "wait", "stop", "worst", "best", "biggest",
    "million", "billion", "mistake", "truth", "actually", "free", "first", "only",
}
DEFAULT_TARGET = 25.0


def plan_rules(spec: CampaignSpec, archetype: str, story_wanted: bool, guidelines_path: Optional[Path] = None) -> guidelines.Rules:
    """The first thing the plan step does: turn the house guidelines and the brief into the rules for this video.
    Everything after this (sourcing, the montage, the build, the checks) follows these rules."""
    return guidelines.resolve(spec, archetype, story_wanted, guidelines.load(guidelines_path))


def decide_layout(rules: guidelines.Rules, frame_w: int, frame_h: int, requested: str = "auto") -> Tuple[str, Tuple[int, int]]:
    """The layout and picture size, decided here and not in the build. A command-line choice wins. Otherwise a
    near-vertical source fills the frame and any other shape keeps its own shape. Blur only if the rules allow it."""
    layout_rules = rules.layout
    explicit = requested in guidelines.SHAPES
    if explicit:
        layout = requested
    elif frame_h and frame_w / frame_h <= build.NARROW_ASPECT:
        layout = "crop"
    else:
        layout = layout_rules.get("shape", "native")
    if layout == "blur" and not explicit and not layout_rules.get("blur", False):
        layout = "native"  # the guidelines say no blur on wide footage
    if layout == "native":
        return layout, build.native_canvas(frame_w, frame_h, int(layout_rules.get("max_width") or build.MAX_NATIVE_WIDTH))
    return layout, (build.WIDTH, build.HEIGHT)


def load_transcript(path: Path) -> List[Segment]:
    """Read Whisper-style JSON: {"segments": [{"start", "end", "text", "words": [...]}]}."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read transcript {path}: {exc}") from exc
    segments = []
    for item in data.get("segments", []):
        try:
            segments.append(
                Segment(float(item["start"]), float(item["end"]), str(item["text"]).strip(), item.get("words") or [])
            )
        except (KeyError, TypeError, ValueError) as exc:
            log.warning("skipping bad transcript segment %r: %s", item, exc)
    return segments


def _score(text: str, seconds: float) -> float:
    words = re.findall(r"[\w']+", text.lower())
    if not words or seconds <= 0:
        return 0.0
    hook = sum(1 for w in words if w in HOOK_WORDS)
    digits = sum(1 for w in words if any(c.isdigit() for c in w))
    return hook * 3 + digits * 2 + text.count("?") * 2 + text.count("!") + (len(words) / seconds) * 2


def pick_window(
    segments: List[Segment], min_len: Optional[float], max_len: Optional[float], duration: float
) -> Tuple[float, float]:
    """Pick the best start and end. Falls back to the file start when there is no transcript."""
    low = min_len or 15.0
    high = max_len or 60.0
    target = min(max(DEFAULT_TARGET, low), high)
    best: Optional[Tuple[float, float, float]] = None
    for i, seg in enumerate(segments):
        start = seg.start
        end = seg.end
        texts = [seg.text]
        for nxt in segments[i + 1 :]:
            if nxt.end - start > target:
                break
            end = nxt.end
            texts.append(nxt.text)
        if end - start < low:
            continue
        score = _score(" ".join(texts), end - start)
        if best is None or score > best[0]:
            best = (score, start, end)
    if best:
        return best[1], best[2]
    return 0.0, round(min(target, duration) if duration else target, 2)


def window_text(segments: List[Segment], start: float, end: float) -> str:
    return " ".join(s.text for s in segments if s.end > start and s.start < end).strip()


def hook_from_text(text: str, limit: int = 9) -> str:
    """First sentence of the text, cut to `limit` words."""
    sentence = re.split(r"(?<=[.!?])\s+", text.strip())[0] if text.strip() else ""
    words = sentence.split()
    hook = " ".join(words[:limit]).rstrip(",;:")
    return hook + ("…" if len(words) > limit else "")


def mentions_keyword(text: str, keywords: List[str]) -> bool:
    """True when text names a keyword. @handles do not count: the brief wants real words."""
    plain = re.sub(r"@\w[\w.]*", " ", text).lower()
    return any(k.lower() in plain for k in keywords)


def ensure_keywords(spec: CampaignSpec, body: str) -> str:
    """Add the brand word to the caption body when the brief requires one and it is missing."""
    if not spec.caption_keywords or mentions_keyword(body, spec.caption_keywords):
        return body
    return f"{body.rstrip()} | {spec.caption_keywords[0]}".strip(" |")


def ensure_all(spec: CampaignSpec, body: str) -> str:
    """Add every name the brief says the caption must carry, when the text does not already hold it."""
    missing = [name for name in spec.caption_all if name.lower() not in body.lower()]
    if not missing:
        return body
    credit = " - ".join(spec.caption_all) if len(missing) == len(spec.caption_all) else " - ".join(missing)
    return f"{body.rstrip()}\n{credit}".strip()


def pick_cast(spec: CampaignSpec, name: str) -> Tuple[str, str]:
    """(name, handle) for a cast member named on the command line. Any clear part of the name is enough."""
    if not name:
        return "", ""
    wanted = name.strip().lower().lstrip("@")
    hits = [(n, h) for n, h in spec.cast.items() if wanted in n.lower() or wanted == h.lower().lstrip("@")]
    if len(hits) != 1:
        raise ValueError(f"'{name}' matches {len(hits)} cast members; choose one of: {', '.join(spec.cast) or 'the brief lists none'}")
    return hits[0]


def apply_brief_extras(plan: VideoPlan, spec: CampaignSpec, cast: str = "", title: str = "", cta_index: int = 0) -> None:
    """Add what a brief asks for on top of the usual plan: the call to action, the cast tag and the title."""
    name, handle = pick_cast(spec, cast)
    cta = spec.cta_lines[cta_index % len(spec.cta_lines)] if spec.cta_lines else ""
    if title:
        plan.hook_text = title
    elif name and plan.hook_text and not plan.hook_text.lower().startswith(name.lower()):
        plan.hook_text = f"{name}: {plan.hook_text}"  # the brief wants the creator's name first
    if spec.cta_on_screen:
        plan.cta = cta
    if cta or handle:
        extra = dataclasses.replace(
            spec,
            required_text=spec.required_text + ([cta] if cta else []),
            tags=spec.tags + ([handle.lstrip("@")] if handle else []),
        )
        plan.caption = build_caption(extra, plan.caption_body, plan.extra_hashtags)


def build_caption(spec: CampaignSpec, body: str, extras: Optional[List[str]] = None) -> str:
    """Body, required phrases, then disclosure, required hashtags and reach tags, then handles.

    `extras` are reach hashtags we add. They go after the tags the brief requires, and they are
    dropped when the brief allows no other hashtags.
    """
    lines = [ensure_all(spec, body.strip())] if (body.strip() or spec.caption_all) else []
    lines += spec.required_text
    mentions = ["@" + t for t in spec.tags]
    disclosure = spec.disclosure[:1] if spec.disclosure_any else spec.disclosure
    hashtags = [] if spec.no_other_hashtags else spec.required_hashtags
    tags: List[str] = []
    for tag in disclosure + hashtags:
        if tag.lower() not in (t.lower() for t in tags):
            tags.append(tag)
    extra = [] if spec.no_other_hashtags else [e for e in (extras or []) if e.lower() not in (t.lower() for t in tags)]
    if spec.disclosure_own_line and disclosure:
        # The disclosure stands alone, straight after the caption text. Handles go in the text.
        if mentions:
            lines.append(" ".join(mentions))
        lines.append(" ".join(disclosure))
        rest = [t for t in tags if t not in disclosure] + extra
        if rest:
            lines.append(" ".join(rest))
        return "\n".join(lines)
    if spec.hashtags_last:
        # Briefs that say "end with #tags" need the required hashtags as the final words.
        if mentions:
            lines.append(" ".join(mentions))
        tail = extra + tags
    else:
        tail = tags + extra + mentions
    if tail:
        lines.append(" ".join(tail))
    return "\n".join(lines)


_GENERIC_NAME_WORDS = {
    "clip", "clips", "clipping", "campaign", "official", "edits", "edit", "repost", "reposts", "repository",
    "slideshow", "slideshows", "ugc", "viral", "kliping", "basic", "new", "general", "main", "test",
}
_SPORTS = re.compile(r"\b(?:sports?|match|rallies|rally|highlights?|league|game|goal|pickleball|football|soccer)\b", re.I)
_MUSIC = re.compile(r"\b(?:music|song|sound|track|album|single|remix|lyrics?)\b", re.I)


def subject_from_spec(spec: CampaignSpec) -> str:
    """A short, honest label for what the clip is about: a brand, show or league name."""
    if spec.caption_keywords:
        return spec.caption_keywords[0]
    after_colon = re.search(r":\s*([A-Z]{3,})\b", spec.name)
    if after_colon:
        return after_colon.group(1)
    head = re.split(r"[:|\-–—]|\bx\b", re.sub(r"\([^)]*\)", " ", spec.name))[0]  # "Song (Subtitle) Clips" -> "Song"
    words = [w for w in re.findall(r"[\w'’]+", head) if w.lower() not in _GENERIC_NAME_WORDS]
    if words:
        return " ".join(words[:3]).strip()
    # The name says nothing ("Basic Clipping"): a disclosure tag such as #forgeguipartner names the brand.
    for tag in spec.disclosure:
        brand = re.sub(r"(?i)(?:partner|sponsored|ad)$", "", tag.lstrip("#"))
        if len(brand) >= 4:
            return brand.title()
    return ""


def descriptive_hooks(spec: CampaignSpec) -> List[str]:
    """Plain, true hooks for footage with no speech. They describe the clip and promise nothing extra."""
    themed = sourcing.theme_lines(spec)
    if themed:
        return themed[:4]  # lines written for the brief's theme beat a generic label
    subject = subject_from_spec(spec)
    if not subject:
        return ["Watch this", "Best moment", "Don't skip this"]
    context = f"{spec.name} {' '.join(spec.allowed_formats)}"
    if _SPORTS.search(context):
        templates = ["{s} highlight worth watching", "Best moment from {s}", "{s}: watch this play"]
    elif _MUSIC.search(context) or spec.sound_required:
        templates = ["{s} on repeat", "The moment {s} hits", "{s}: turn it up"]
    else:
        templates = ["Best moment from {s}", "{s}: watch this", "A {s} moment to remember"]
    return [t.format(s=subject) for t in templates]


def _dedupe_text(items: List[str]) -> List[str]:
    seen = set()
    out = []
    for item in items:
        if item and item.lower() not in seen:
            seen.add(item.lower())
            out.append(item)
    return out


def has_burned_text(spec: CampaignSpec, footage: Optional[Path]) -> bool:
    """True when the provided clips already carry on-screen text (the brief or the file name says so)."""
    name = re.sub(r"[_\-.]", " ", footage.stem.lower()) if footage else ""
    return spec.footage_has_text or bool(re.search(r"\btext\b", name))


def use_overlays(spec: CampaignSpec, footage: Optional[Path], mode: str = "auto") -> bool:
    if mode == "on":
        return True
    if mode == "off":
        return False
    return not has_burned_text(spec, footage)


def example_caption(spec: CampaignSpec) -> str:
    """First brief example caption, without the tag handles we add ourselves."""
    for example in spec.caption_examples:
        cleaned = example
        for tag in spec.tags:
            cleaned = re.sub(rf"@{re.escape(tag)}\b", "", cleaned, flags=re.I)
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,.-")
        if cleaned:
            return cleaned
    return ""


def deterministic_plan(
    spec: CampaignSpec,
    archetype: str,
    segments: List[Segment],
    duration: float,
    footage: Optional[Path] = None,
    overlays: str = "auto",
    extras: Optional[List[str]] = None,
    loudness: Optional[List[float]] = None,
) -> VideoPlan:
    start, end = pick_window(segments, spec.min_len, spec.max_len, duration)
    loud_note = ""
    if not segments and loudness and duration > (end - start) * 1.3:
        # No speech to cut around: start at the loudest stretch, not at a quiet intro.
        length = end - start
        start = energy.best_start(loudness, length)
        end = start + length
        if start > 0:
            loud_note = f"no speech: started at the loudest {length:.0f}s, at {start:.0f}s"
    if duration:
        end = min(end, duration)
    text = window_text(segments, start, end)
    # A sound edit gets its audio replaced in the app, so words spoken in the footage make a poor hook.
    speech_hook = "" if archetype == "sound_edit" else hook_from_text(text)
    example = example_caption(spec)
    draw = use_overlays(spec, footage, overlays)

    notes: List[str] = []
    if loud_note:
        notes.append(loud_note)
    elif not segments:
        notes.append("no usable speech: used the start of the file")
    variants: List[str] = []
    if draw:
        templates = descriptive_hooks(spec)
        example_hook = hook_from_text(example) if example and len(example.split()) <= 9 else ""
        hook = speech_hook or example_hook or templates[0]
        if not speech_hook:
            source = "the brief's example caption" if example_hook else "a descriptive template"
            notes.append(f"no usable speech: hook comes from {source}")
        variants = _dedupe_text([hook] + templates + spec.hook_examples[:2])
    else:
        hook = ""
        notes.append("footage already has on-screen text: no hook or caption overlays drawn")
    body = speech_hook or example or descriptive_hooks(spec)[0]  # a caption is never only hashtags
    plan = VideoPlan(
        archetype=archetype,
        start=round(start, 2),
        end=round(end, 2),
        hook_text=hook,
        hook_variants=variants,
        caption_body=ensure_keywords(spec, body) if body or spec.caption_keywords else "",
        overlays=draw,
        source="deterministic",
        notes=notes,
    )
    plan.extra_hashtags = [] if spec.no_other_hashtags else list(extras or [])
    plan.caption = build_caption(spec, plan.caption_body, plan.extra_hashtags)
    return plan


def _plan_data(text: str, spec: CampaignSpec, duration: float) -> Dict[str, Any]:
    """Parse and validate a plan answer. Raises LLMError when the window or hook cannot be used."""
    data = parse_json_object(text)
    try:
        start = float(data["start"])
        end = float(data["end"])
        hook = str(data["hook_text"]).strip()
    except (KeyError, TypeError, ValueError) as exc:
        raise LLMError(f"plan answer is missing a field or has a bad value: {exc}") from exc
    length = end - start
    bounds_ok = 0 <= start < end and (not duration or end <= duration + 0.5)
    len_ok = (spec.min_len is None or length >= spec.min_len - 0.5) and (
        spec.max_len is None or length <= spec.max_len + 0.5
    )
    if not (bounds_ok and len_ok and hook):
        raise LLMError("plan window or hook is out of bounds")
    return data


def llm_plan(
    spec: CampaignSpec,
    archetype: str,
    segments: List[Segment],
    duration: float,
    client: LLMClient,
    footage: Optional[Path] = None,
    overlays: str = "auto",
    extras: Optional[List[str]] = None,
    loudness: Optional[List[float]] = None,
) -> VideoPlan:
    """One Claude call. Invalid output falls back to the deterministic plan."""
    base = deterministic_plan(spec, archetype, segments, duration, footage, overlays, extras, loudness)
    transcript = "\n".join(f"[{s.start:.1f}-{s.end:.1f}] {s.text}" for s in segments)[:6000]
    system = (
        "You plan one short vertical video. Reply with one JSON object only. "
        "The first 3 seconds must grab attention. Never promise what the clip does not show."
    )
    user = json.dumps(
        {
            "campaign": spec.name,
            "rules": {
                "min_len": spec.min_len,
                "max_len": spec.max_len,
                "hook_rules": spec.hook_rules,
                "banned_words": spec.banned_words,
                "caption_must_mention_one_of": spec.caption_keywords,
            },
            "duration": duration,
            "transcript": transcript,
            "reply_keys": {
                "start": "seconds",
                "end": "seconds",
                "hook_text": "max 9 words, shown in first 3 seconds",
                "hook_variants": "3 alternative hooks",
                "caption_body": "one short line",
            },
        }
    )
    def check(text: str) -> None:
        _plan_data(text, spec, duration)  # a provider whose window or hook is unusable is skipped

    try:
        data = _plan_data(ask_json(client, system, user, check), spec, duration)
    except LLMError as exc:
        base.notes.append(f"LLM plan rejected, used deterministic plan: {exc}")
        log.warning("LLM plan rejected: %s", exc)
        return base
    start, end, hook = float(data["start"]), float(data["end"]), str(data["hook_text"]).strip()
    body = ensure_keywords(spec, str(data.get("caption_body") or hook).strip())
    plan = VideoPlan(
        archetype=archetype,
        start=round(start, 2),
        end=round(min(end, duration) if duration else end, 2),
        hook_text=hook,
        hook_variants=[str(v) for v in (data.get("hook_variants") or [])][:3],
        caption_body=body,
        overlays=base.overlays,
        source="llm",
        llm_provider=str(getattr(client, "last_provider", "") or ""),
        notes=[n for n in base.notes if "on-screen text" in n],
    )
    if not plan.overlays:
        plan.hook_text = ""  # the footage's own text is the hook
    plan.extra_hashtags = base.extra_hashtags
    plan.caption = build_caption(spec, body, plan.extra_hashtags)
    return plan
