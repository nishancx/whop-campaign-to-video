"""Step 2: turn raw campaign text into a CampaignSpec.

The heuristic pass is free and runs first. An optional LLM pass only fills gaps.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

from .llm import LLMClient, LLMError, ask_json, parse_json_object
from . import reach
from .models import CampaignSpec

log = logging.getLogger(__name__)

DISCLOSURE_TAGS = {"#ad", "#advertisement", "#sponsored", "#paidpartnership"}
FOOTAGE_HOSTS = ("drive.google.com", "dropbox.com", "youtube.com", "youtu.be", "twitch.tv")
FORMAT_MAP = (
    ("long-form", "long_form"),
    ("long form", "long_form"),
    ("faceless", "ugc_faceless"),
    ("with face", "ugc_face"),
    ("slideshow", "slideshow"),
    ("clipping", "clipping"),
    ("reposting", "repost"),
    ("sound", "sound"),
    ("logo", "logo"),
)
STOPWORDS = {"the", "and", "to", "of", "a", "in", "is", "for", "you", "your", "with", "on", "are"}
LLM_LIST_KEYS = ("caption_keywords", "required_text","required_hashtags", "disclosure", "tags", "banned_words", "hook_rules")
LLM_VALUE_KEYS = ("min_len", "max_len", "tier1_percent", "engagement_floor", "ai_policy")


def _dedupe(items: List[str]) -> List[str]:
    seen = set()
    out = []
    for item in items:
        key = item.lower()
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out


def _formats(content_types: List[str]) -> List[str]:
    out = []
    for name in content_types:
        low = name.lower()
        for needle, label in FORMAT_MAP:
            if needle in low:
                out.append(label)
                break
        else:
            if "ugc" in low:
                out.append("ugc_face")
    return _dedupe(out)


def _is_non_english(text: str) -> bool:
    words = re.findall(r"[A-Za-z']+", text.lower())
    if len(words) < 8:
        return False
    return sum(1 for w in words if w in STOPWORDS) / len(words) < 0.06


def _first_float(patterns: List[str], text: str) -> Optional[float]:
    for pattern in patterns:
        match = re.search(pattern, text, re.I)
        if match:
            return float(match.group(1))
    return None


def _ai_policy(text: str) -> Optional[str]:
    if re.search(r"\bai slop\b|fully ai[- ]generated|\bno ai[- ](?:generated|content|video)", text, re.I):
        return "banned"
    if re.search(r"generate your own ai videos|original ai videos", text, re.I):
        return "required"
    if re.search(r"ai[- ]generated.{0,40}(?:welcome|allowed)|ai (?:content|visuals).{0,25}(?:welcome|allowed)", text, re.I):
        return "allowed"
    return None


_OPTIONAL_CONTEXT = re.compile(
    r"you can add|\boptional\b|for reach|a few more|feel free|\bsuggest|\bideas?\b|\bexamples?\b|\brecommended\b",
    re.I,
)
_HASHTAG = re.compile(r"#[A-Za-z][A-Za-z0-9_]*")  # must start with a letter: "#1" is a number, not a tag


def _required_hashtags(text: str) -> List[str]:
    """Hashtags in the brief. Skips any that sit in an optional or recommended block.

    A line that calls hashtags optional, with none of its own, opens a block. The block lasts for
    the hashtag lines that follow it.
    """
    found: List[str] = []
    in_block = False
    for line in text.splitlines():
        has_tag = bool(_HASHTAG.search(line))
        optional_line = bool(_OPTIONAL_CONTEXT.search(line))
        if optional_line and not has_tag:
            in_block = True
            continue
        if in_block and has_tag:
            continue  # inside the optional block
        in_block = False
        if not optional_line:
            found += _HASHTAG.findall(line)
    return _dedupe(found)


def _length_range(text: str) -> Optional[Tuple[float, float]]:
    """A 'min-max seconds' range, ignoring hook timings such as 'first 1-3 seconds'."""
    for match in re.finditer(r"(\d{1,3})\s*[–\-]\s*(\d{1,3})\s*(?:s\b|sec)", text, re.I):
        before = text[max(0, match.start() - 25) : match.start()].lower()
        if any(word in before for word in ("first", "hook", "intro", "open", "build", "start", "beginning")):
            continue
        return float(match.group(1)), float(match.group(2))
    return None


# "(?:[^.\n]|\.(?=\w))" stays inside a sentence but allows dots in file names such as cnpl_icon.png
_IN_SENTENCE = r"(?:[^.\n]|\.(?=\w))"
_WM_LINE = re.compile(
    rf"watermark{_IN_SENTENCE}{{0,120}}\b(?:must|has to|should|required|mandatory|visible)\b"
    rf"|\b(?:must|required|mandatory)\b{_IN_SENTENCE}{{0,40}}\bwatermark"
    rf"|\b(?:add|place|put|overlay|include|show|display|keep)\b{_IN_SENTENCE}{{0,30}}\blogo\b{_IN_SENTENCE}{{0,50}}"
    r"(?:on screen|on every|in every|throughout|for the entire|the whole)"
    r"|\b(?:every|each|all) (?:clip|video|post)s? (?:must |needs? to |has to )?(?:be with|include|have|show|feature) "
    r"(?:the |a |our )?(?:brand )?(?:logo|watermark)",
    re.I,
)
_WM_FILE = re.compile(r"([\w\-.]+\.(?:png|webp|jpe?g))\b", re.I)
_WM_POS = re.compile(r"\b(top|upper|bottom|lower)(?:[ -]?(left|right))?\b", re.I)


def _watermark_rules(text: str, logo_required: bool) -> Tuple[bool, str, str]:
    """(required, asset file name, corner). The corner is empty when the brief names none."""
    for line in text.splitlines():
        if _WM_LINE.search(line):
            name = _WM_FILE.search(line)
            pos = _WM_POS.search(line)
            corner = ""
            if pos:
                vertical = "top" if pos.group(1).lower() in ("top", "upper") else "bottom"
                corner = f"{vertical}-{(pos.group(2) or 'left').lower()}"
            return True, name.group(1) if name else "", corner
    return logo_required, "", ""


_LIST_LINE = re.compile(r"^\s*(?:\d{1,2}[.)]|[-•*✔☐])\s+(.{8,260})$")
_NEGATIVE = re.compile(r"\b(?:no|not|never|rejected?|rejection|removed|don'?t|do not|must not|without)\b", re.I)
_MANUAL = re.compile(r"\bmust\b|at least|watermark|read the|\bsend\b|post from|analytics", re.I)
_STRONG_MANUAL = re.compile(r"watermark|at least \d+ days|read the|\bsend\b[^.]{0,30}analytics|post from", re.I)
_HANDLED = re.compile(r"#\w|@\w|seconds|audience|hashtag|[“\"”]", re.I)  # already checked, or quoted example text


def _list_rules(text: str) -> Tuple[List[str], List[str]]:
    """Numbered or bulleted rule lines. Returns (rejection rules, manual requirements)."""
    rejections: List[str] = []
    manual: List[str] = []
    for line in text.splitlines():
        match = _LIST_LINE.match(line)
        if not match:
            continue
        item = match.group(1).strip()
        if _HANDLED.search(item) and not _NEGATIVE.search(item):
            continue
        if _STRONG_MANUAL.search(item) and not _HANDLED.search(item):
            manual.append(item)  # a task for a person, even when the sentence also says "never"
        elif _NEGATIVE.search(item):
            rejections.append(item)
        elif _MANUAL.search(item):
            manual.append(item)
    return _dedupe(rejections)[:25], _dedupe(manual)[:15]


def _required_mentions(raw: Dict[str, Any], text: str) -> List[str]:
    """Handles the caption must tag. Prefer the structured rule, else read 'tag @x' lines."""
    structured = [m for m in (raw.get("mentions") or []) if m]
    if structured:
        return _dedupe(structured)
    found: List[str] = []
    for line in text.splitlines():
        if not re.search(r"\b(?:tag|mention)\b", line, re.I):
            continue
        if re.search(r"not required|optional|feel free", line, re.I):
            continue
        found += [m.rstrip(".") for m in re.findall(r"(?<![\w.])@([A-Za-z0-9_.]{2,30})", line)]
    return _dedupe(found)


def _caption_keywords(text: str) -> List[str]:
    """Brand and product words a caption must mention, from lines like
    'A caption that mentions Boxabl' and 'relevant to Boxabl - the Casita, foldable homes'."""
    words: List[str] = []
    brand = re.search(r"[Cc]aption[^.\n]{0,40}?\bmentions?\s+([A-Z][A-Za-z]+)", text)
    if brand:
        words.append(brand.group(1))
    rel = re.search(r"relevant to\s+([A-Z][A-Za-z]+)\s*[—–-]\s*([^.\n]+)\.", text)
    if rel:
        words.append(rel.group(1))
        for item in rel.group(2).split(","):
            item = re.sub(r"^(?:and\s+)?(?:the\s+)?", "", item.strip(), flags=re.I)
            if item and item.lower() not in {"product", "products"}:
                words.append(item)
    return _dedupe(words)[:8]


_EXAMPLE_HEADING = re.compile(
    r"example[^\n]{0,40}(?:text|captions?|hooks?|on-?screen)|(?:text|captions?|hooks?)[^\n]{0,20}examples?", re.I
)


def _example_block_quotes(text: str) -> List[str]:
    """Quoted lines under a heading such as 'Example On-Screen Text / Captions:'."""
    lines = text.splitlines()
    found: List[str] = []
    for i, line in enumerate(lines):
        if not _EXAMPLE_HEADING.search(line):
            continue
        for near in lines[i : i + 7]:
            for quote in re.findall(r"[“\"]([^”\"\n]{8,120})[”\"]", near):
                words = quote.split()
                if 3 <= len(words) <= 14 and "@" not in quote and "#" not in quote:
                    found.append(quote.strip())
    return _dedupe(found)[:6]


def _caption_examples(text: str) -> List[str]:
    """Sample captions the brief offers, from 'e.g. "..."', 'Example caption: ...' and 'Optional Caption: ...'."""
    found: List[str] = []
    for match in re.finditer(r"(?:e\.g\.|example caption:|optional caption:|caption example:)\s*[“\"]?([^”\"\n]{8,160})", text, re.I):
        sentence = re.split(r",\s*must\b", match.group(1), flags=re.I)[0].strip().rstrip(".,; ")
        if sentence and "must" not in sentence.lower()[:8]:
            found.append(sentence)
    return _dedupe(found)[:5]


def _hook_examples(text: str) -> List[str]:
    """Quoted sample hooks. A line that mentions a hook opens a window of the next few lines."""
    found: List[str] = []
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if not re.search(r"\bhooks?\b", line, re.I):
            continue
        for near in lines[i : i + 8]:
            for quote in re.findall(r"[“\"]([^”\"\n]{8,90})[”\"]", near):
                words = quote.split()
                if 3 <= len(words) <= 12 and "@" not in quote and "#" not in quote:
                    found.append(quote.strip())
    return _dedupe(found)[:6]


def _likes_per_thousand(text: str) -> Optional[float]:
    """'10 likes per 1,000 views' means a 1% engagement floor."""
    match = re.search(r"(\d+(?:\.\d+)?)\s*(?:\+\s*)?likes per 1,?000 views", text, re.I)
    return float(match.group(1)) / 10.0 if match else None


def _caption_all(text: str) -> List[str]:
    """Names the caption must carry, from 'Identify the artist as X and the song as Y in the post or caption'."""
    match = re.search(
        r"\bidentify (?:the )?artist as\s+(.+?)\s+and (?:the )?song as\s+(.+?)(?:\s+in (?:the |your )?(?:post|caption)|[.\n]|$)",
        text,
        re.I,
    )
    if not match:
        return []
    return _dedupe([match.group(1).strip(" ,.\"'"), match.group(2).strip(" ,.\"'")])


_PLAIN_TASK = re.compile(r"^\s*(?:Disclose|Direct viewers|Submit the|Use only material)\b[^\n]{8,240}$", re.M)


def _plain_tasks(text: str) -> List[str]:
    """Plain sentences that tell the poster to do something a script cannot check."""
    return _dedupe([m.group(0).strip() for m in _PLAIN_TASK.finditer(text)])[:6]


_REAL_FOOTAGE = re.compile(
    r"\breal footage\b|\bno ai[- ]generated\b|\bnot ai[- ]generated\b|ai[- ]generated (?:video|footage|content|players?|clips?)[^.\n]{0,40}(?:not allowed|banned|rejected|prohibited)"
    r"|\bno ai (?:video|footage|content|slop)\b|\bai slop\b|\bauthentic footage\b|\bfilmed (?:yourself|by you)\b|\bno (?:fake|synthetic) (?:video|footage)\b",
    re.I,
)


def _real_footage_required(text: str, ai_policy: Optional[str]) -> bool:
    """True when the brief wants real footage, so nothing may be AI-generated."""
    return ai_policy == "banned" or bool(_REAL_FOOTAGE.search(text))


_ASPECT = re.compile(r"\b9\s*[:x]\s*16\b")
_CTA_SCREEN = re.compile(r"\b(?:cta|call to action)\b[^.\n]{0,60}\bon[ -]?screen\b|\bon[ -]?screen\b[^.\n]{0,30}\b(?:cta|call to action)\b", re.I)
_TITLE_REQUIRED = re.compile(r"\b(?:every|each|all) (?:clip|video|post)s? (?:must |needs? to |has to )?(?:have|include|show)s? (?:an? )?on[ -]?screen title\b", re.I)
_CAST_REQUIRED = re.compile(r"\btag the correct cast\b|\btag the cast\b", re.I)
_CTA_HEADING = re.compile(r"^\s*(?:\d+\.\s*)?(?:ctas?|calls? to action)\s*:?\s*$", re.I)
_CTA_VERB = re.compile(r"^(?:watch|download|stream|episode|get|check|follow|subscribe|visit|tune|link|catch|see)\b", re.I)
_CAST_LINE = re.compile(r"^\s*(.{2,40}?)\s*[\u2014\u2013-]\s*(@[\w.]{2,40})\s*$")


def _cta_lines(text: str) -> List[str]:
    """The example calls to action listed under a "CTAs" heading."""
    lines, inside = [], False
    for raw in text.splitlines():
        line = raw.strip()
        if _CTA_HEADING.match(line):
            inside = True
        elif inside and re.match(r"^\d+\.\s+\S", line):
            break  # the next numbered section
        elif inside and _CTA_VERB.match(line) and len(line) <= 90 and not line.lower().startswith("when "):
            lines.append(line)
    return _dedupe(lines)


def _cast(text: str) -> Dict[str, str]:
    """Name and handle pairs, such as "Jane Doe - @janedoe"."""
    found: Dict[str, str] = {}
    for line in text.splitlines():
        match = _CAST_LINE.match(line)
        if match:
            found[match.group(1).strip()] = match.group(2)
    return found if len(found) >= 2 else {}


def _footage_key(url: str) -> str:
    """Identify a link by path, keeping only the video id so share parameters do not split it."""
    parsed = urlparse(url)
    video = parse_qs(parsed.query).get("v", [""])[0]
    return f"{parsed.netloc}{parsed.path}?v={video}" if video else f"{parsed.netloc}{parsed.path}"


def _rejection_rules(text: str) -> List[str]:
    out = []
    for line in text.splitlines():
        stripped = line.strip()
        if re.match(r"^[❌🚫⚠]", stripped):
            out.append(re.sub(r"^[❌🚫⚠️\s]+", "", stripped).strip())
        elif re.match(r"^No [A-Za-z]", stripped) and 10 < len(stripped) < 200:
            out.append(stripped)
    return _dedupe([r for r in out if r])[:25]


def extract_heuristic(raw: Dict[str, Any]) -> CampaignSpec:
    brief_text = "\n".join([raw.get("description") or "", raw.get("guidelines") or ""])
    docs = list((raw.get("docs") or {}).values())
    text = "\n".join([brief_text] + docs).replace("\xa0", " ")
    payout = raw.get("payout") or {}

    # A hashtag after "No" or "do not use" is forbidden, not required ("No #Ad").
    forbidden_tags = _dedupe(
        re.findall(r"(?:\bno|\bnever(?: use)?|\bdo not (?:use|add|include)|\bdon'?t (?:use|add|include))\s+(#[A-Za-z0-9_]+)", text, re.I)
    )
    forbidden_lower = {t.lower() for t in forbidden_tags}
    hashtags = [h for h in _required_hashtags(text) if h.lower() not in forbidden_lower]
    disclosure = [h for h in hashtags if h.lower() in DISCLOSURE_TAGS or h.lower().endswith("partner")]
    required = [h for h in hashtags if h not in disclosure]
    mentions = _required_mentions(raw, text)

    min_len = max_len = None
    rng = _length_range(text)
    if rng:
        min_len, max_len = rng
    exact = _first_float([r"exactly\s+(\d{1,3})\s*s\b"], text)
    if exact:
        min_len = max_len = exact
    if min_len is None:
        min_len = _first_float(
            [r"(?:minimum|min\.?|at least)[^.\n]{0,25}?(\d{1,3})\s*(?:s\b|sec)"], text
        )
    if max_len is None:
        max_len = _first_float([r"(?:maximum|max\.?)[^.\n]{0,25}?(\d{1,3})\s*(?:s\b|sec)"], text)

    required_text: List[str] = []
    for line in text.splitlines():
        if re.search(r"caption", line, re.I) and re.search(r"must (?:say|include|mention)|required caption", line, re.I):
            required_text += re.findall(r"[“\"]([^”\"]{3,100})[”\"]", line)

    required_text += [t for t in (raw.get("caption_text") or []) if t]
    # Lines such as "2. Say Beast Games: World Champions is on Prime Video."
    for line in text.splitlines():
        say = re.match(r"^\s*(?:\d+[.)]\s*)?(?:Caption (?:must )?says?|Say)\s+([A-Z][^\n]{5,120}?)\.?\s*$", line)
        if say:
            required_text.append(say.group(1).strip())

    wm_required, wm_file, wm_position = _watermark_rules(text, bool(raw.get("logo_required")))
    list_rejections, manual_requirements = _list_rules(text)
    rejection_rules = _dedupe(_rejection_rules(text) + list_rejections)[:30]

    banned: List[str] = []
    match = re.search(r"banned words[^:\n]*:\s*([^\n]+)", text, re.I)
    if match:
        banned = [w.strip(" .") for w in re.split(r",|\bor\b", match.group(1)) if w.strip(" .")]

    hooks = [
        s.strip()
        for s in re.split(r"[.\n]", text)
        if "hook" in s.lower() and 10 < len(s.strip()) < 200
    ][:4]

    formats = _formats(raw.get("content_types") or [])
    links: List[str] = []
    seen_links = set()
    qr_links = {_footage_key(u.rstrip(".,")) for line in text.splitlines() if re.search(r"\bqr\b", line, re.I) for u in re.findall(r"https?://[^\s)\]\"']+", line)}
    for url in list(raw.get("references") or []) + re.findall(r"https?://[^\s)\]\"']+", text):
        url = url.rstrip(".,")
        key = _footage_key(url)  # same folder with and without share query
        if any(h in url for h in FOOTAGE_HOSTS) and key not in seen_links and key not in qr_links:
            seen_links.add(key)
            links.append(url)

    only_face = bool(formats) and set(formats) <= {"ugc_face"}
    needs_face = only_face or bool(re.search(r"shows? (?:their|your) face|face[- ]to[- ]camera", text, re.I))

    return CampaignSpec(
        campaign_id=raw.get("id", ""),
        name=raw.get("name", ""),
        url=raw.get("url", ""),
        cpm=payout.get("cpm"),
        min_payout=payout.get("min"),
        max_payout=payout.get("max"),
        platforms=_dedupe(payout.get("platforms") or []),
        allowed_formats=formats,
        min_len=min_len,
        max_len=max_len,
        footage_links=_dedupe(links)[:20],
        ai_policy=_ai_policy(text),
        sound_required=bool(
            re.search(r"official (?:sound|audio)|campaign sounds?|use one of the[^.\n]{0,20}sounds?|use the (?:provided|campaign) sound", text, re.I)
        )
        and not re.search(r"no official audio", text, re.I),
        required_text=_dedupe(required_text),
        required_hashtags=required,
        disclosure=disclosure,
        tags=mentions,
        banned_words=_dedupe(banned + forbidden_tags),
        description=(raw.get("description") or "")[:400],
        categories=list(raw.get("categories") or []),
        target_regions=reach.extract_regions(text),
        caption_keywords=_caption_keywords(text),
        caption_all=_caption_all(text),
        caption_examples=_dedupe(_caption_examples(text) + _example_block_quotes(text))[:6],
        hook_examples=_dedupe(_hook_examples(text) + _example_block_quotes(text))[:6],
        footage_has_text=bool(
            re.search(
                r"clips? with text|text clips|with text overlays?|already (?:has|have|includes?|contains?) text|burned[- ]in (?:text|captions)",
                text,
                re.I,
            )
        ),
        disclosure_any=bool(
            re.search(r"(?:one|any) of (?:the following|these)[^#]{0,200}#(?:Ad|Advertisement|Sponsored)\b", text, re.I | re.S)
        ),
        disclosure_own_line=bool(disclosure)
        and bool(re.search(r"alone on its own|own separate line|on its own line", text, re.I)),
        no_other_hashtags=bool(re.search(r"no other hashtags", text, re.I)),
        hashtags_last=bool(re.search(r"end (?:every video |your caption |the caption )?with\s+#", text, re.I)),
        no_ai_voice=bool(
            re.search(
                r"\bno ai[- ](?:voice|voiceover|narration)|ai voiceovers?[^.\n]{0,40}(?:not allowed|banned)"
                r"|^\s*(?:[-•*]\s*)?ai (?:voice|narration|voiceovers?)\b",
                text,
                re.I | re.M,
            )
        ),
        manual_requirements=_dedupe(manual_requirements + _plain_tasks(text))[:15],
        watermark_required=wm_required,
        watermark_file=wm_file,
        watermark_position=wm_position,
        no_black_bars=bool(re.search(r"\bno [^.\n]{0,30}black bars|black bars? (?:are|is) not allowed|without black bars", text, re.I)),
        english_only=bool(
            re.search(r"english (?:content )?only|only[^.\n]{0,20}in english|(?:post|posts|posted) in english|^language:\s*english", text, re.I | re.M)
        ),
        official_footage_only=bool(
            re.search(r"approved (?:folder|footage)|official (?:footage|assets|content) only|only (?:from )?(?:the )?official", text, re.I)
        ),
        rejection_rules=rejection_rules,
        language="en",
        tier1_percent=_first_float(
            [r"(\d{2})\s*%\+?[^.\n]{0,70}?\b(?:US|UK|T1|Tier\s*1)\b"], text
        ),
        engagement_floor=_first_float(
            [r"(\d+(?:\.\d+)?)\s*%\s*engagement", r"engagement rate[^.\n]{0,20}?(\d+(?:\.\d+)?)\s*%"], text
        )
        or _likes_per_thousand(text),
        hook_rules=hooks,
        needs_face=needs_face,
        needs_app_access=bool(
            re.search(r"screen recording|app (?:footage|recording|demo)|show(?:ing)? the (?:real |actual )?app", text, re.I)
        ),
        non_english=_is_non_english(brief_text),
        thin_brief=len(text.strip()) < 150,
        brief_restricted=bool(raw.get("restricted")),
        provided_footage_only=bool(raw.get("provided_only")),
        real_footage_required=_real_footage_required(text, _ai_policy(text)),
        aspect="9:16" if _ASPECT.search(text) else "",
        cta_lines=_cta_lines(text),
        cta_on_screen=bool(_CTA_SCREEN.search(text)),
        title_required=bool(_TITLE_REQUIRED.search(text)),
        cast=_cast(text),
        cast_tag_required=bool(_CAST_REQUIRED.search(text)),
    )


def llm_fill(spec: CampaignSpec, raw: Dict[str, Any], client: LLMClient) -> CampaignSpec:
    """Ask the LLM only for values the heuristic pass left empty. Never overwrite known values."""
    text = "\n".join(
        [raw.get("description") or "", raw.get("guidelines") or ""] + list((raw.get("docs") or {}).values())
    )[:12000]
    system = (
        "You extract facts from a video campaign brief. Reply with one JSON object only. "
        "Copy facts from the text. Use null or [] when the text does not say. Never guess."
    )
    user = (
        "Keys: required_text (list of exact caption phrases), required_hashtags, disclosure, tags (handles "
        "without @), banned_words, hook_rules, min_len (seconds), max_len (seconds), tier1_percent, "
        'engagement_floor (percent), ai_policy ("banned"|"allowed"|"required"|null).\n\nBRIEF:\n' + text
    )
    try:
        data = parse_json_object(ask_json(client, system, user))
    except LLMError as exc:
        log.warning("LLM extraction failed, keeping heuristic result: %s", exc)
        return spec
    for key in LLM_LIST_KEYS:
        value = data.get(key)
        if not getattr(spec, key) and isinstance(value, list):
            setattr(spec, key, [str(v) for v in value if v])
    for key in LLM_VALUE_KEYS:
        value = data.get(key)
        if getattr(spec, key) is None and value is not None:
            setattr(spec, key, value)
    return spec
