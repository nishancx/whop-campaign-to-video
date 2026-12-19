"""Plan for reach: extra hashtags, target regions and posting windows.

No LLM and no network. Everything here is a general habit of short-video audiences, not a measured
result for any account. The plan says so, and it never overrides a brief's own rules.
"""

from __future__ import annotations

import re
import unicodedata
from datetime import datetime, time, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .models import CampaignSpec

DEFAULT_REGIONS = ["US", "UK", "CA", "AU"]
DEFAULT_MAX_HASHTAGS = 5
SPAM_TAGS = {"#fyp", "#foryou", "#foryoupage", "#viral", "#trending", "#xyzbca"}

# First matching rule gives the niche tags. More specific rules come first.
NICHE_TAGS: List[Tuple[str, List[str]]] = [
    (r"pickleball", ["#pickleball", "#pickleballhighlights"]),
    (r"hyrox|crossfit", ["#hyrox", "#fitness"]),
    (r"running|marathon|runner", ["#running", "#runningtips"]),
    (r"gym|workout|fitness|lifting", ["#fitness", "#gymtok"]),
    (r"football|soccer|premier league", ["#football", "#footballhighlights"]),
    (r"basketball|nba", ["#basketball", "#basketballhighlights"]),
    (r"poker", ["#poker", "#pokerhighlights"]),
    (r"roblox", ["#roblox", "#robloxgames"]),
    (r"gta|grand theft", ["#gta6", "#gaming"]),
    (r"gam(?:e|ing|eplay)\b", ["#gaming", "#gamingclips"]),
    (r"edm|rave|festival|nye|countdown|club|dj", ["#edm", "#festival"]),
    (r"music|song|single|album|sound", ["#newmusic", "#musiclovers"]),
    (r"podcast|interview", ["#podcast", "#podcastclips"]),
    (r"entrepreneur|business|coach|mentor|mindset", ["#entrepreneur", "#businesstips"]),
    (r"skincare|beauty|cosmetic", ["#skincare", "#skincareroutine"]),
    (r"vpn|software|\bapp\b|\bai\b|tech", ["#tech", "#apps"]),
    (r"trading|finance|fintech|payments?|invest", ["#finance", "#fintech"]),
    (r"reality|tv series|tv show|prime video|netflix", ["#tvshows", "#realitytv"]),
    (r"home (?:design|decor|tour)|house tour|real estate|tiny (?:home|house)", ["#homedesign", "#tinyhome"]),
]

# One broad, category-level tag per niche.
BROAD_TAGS: List[Tuple[str, str]] = [
    (r"sport|pickleball|football|basketball|fitness|hyrox|running|gym", "#sports"),
    (r"music|song|sound|edm|dj|festival", "#music"),
    (r"gam(?:e|ing|eplay)\b|roblox|esports|poker", "#gaming"),
    (r"business|entrepreneur|coach|mentor|finance|trading|payments?", "#business"),
    (r"health|wellness|skincare|beauty", "#wellness"),
    (r"tech|vpn|software|\bapp|\bai\b", "#technology"),
    (r"entertainment|tv|reality|podcast|interview|show", "#entertainment"),
    (r"lifestyle|travel|home", "#lifestyle"),
]

REGION_WORDS = {
    "united states": "US", "usa": "US", "us": "US",
    "united kingdom": "UK", "uk": "UK", "gb": "UK", "britain": "UK",
    "canada": "CA", "ca": "CA", "can": "CA",
    "australia": "AU", "au": "AU", "aus": "AU",
    "new zealand": "NZ", "nz": "NZ",
    "ireland": "IE", "ie": "IE",
    "germany": "DE", "de": "DE",
    "eu": "EU", "europe": "EU",
}
REGION_TZ: Dict[str, List[Tuple[str, str]]] = {
    "US": [("America/New_York", "US East"), ("America/Los_Angeles", "US West")],
    "UK": [("Europe/London", "UK")],
    "CA": [("America/Toronto", "Canada East")],
    "AU": [("Australia/Sydney", "Australia East")],
    "NZ": [("Pacific/Auckland", "New Zealand")],
    "IE": [("Europe/Dublin", "Ireland")],
    "DE": [("Europe/Berlin", "Germany")],
    "EU": [("Europe/Paris", "Western Europe")],
}
WEEKDAY_POST = time(18, 0)  # after work and school
WEEKEND_POST = time(11, 0)  # late morning
BASIS = (
    "General short-video habits: evenings after work on weekdays, late mornings at weekends. "
    "Not measured for your account. Compare with your own analytics."
)


def ascii_fold(text: str) -> str:
    """Turn accented letters into plain ones: "Galaté" becomes "Galate"."""
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def _clean(tag: str) -> str:
    return "#" + re.sub(r"[^A-Za-z0-9]", "", ascii_fold(tag.lstrip("#")))


def extract_regions(text: str) -> List[str]:
    """Countries a brief targets, from audience lines. Empty when it names none."""
    found: List[str] = []
    for line in text.splitlines():
        if not re.search(r"audience|viewers?|tier\s*1|\bt1\b|target|countries|market", line, re.I):
            continue
        lowered = line.lower()
        for phrase in ("united states", "united kingdom", "new zealand"):
            if phrase in lowered:
                found.append(REGION_WORDS[phrase])
        for word in ("canada", "australia", "ireland", "germany", "britain", "europe"):
            if re.search(rf"\b{word}\b", lowered):
                found.append(REGION_WORDS[word])
        for token in re.findall(r"\b(USA|US|UK|GB|CA|CAN|AU|AUS|NZ|IE|DE|EU)\b", line):
            found.append(REGION_WORDS[token.lower()])
    seen: List[str] = []
    for code in found:
        if code not in seen:
            seen.append(code)
    return seen


def target_regions(spec: CampaignSpec, override: Optional[List[str]] = None) -> List[str]:
    codes = [c.upper() for c in (override or spec.target_regions or DEFAULT_REGIONS)]
    return [c for c in codes if c in REGION_TZ]


def _context(spec: CampaignSpec) -> str:
    return " ".join([spec.name, spec.description, " ".join(spec.categories), " ".join(spec.allowed_formats)]).lower()


def subject_tag(subject: str) -> str:
    tag = _clean(subject)
    return tag if 4 <= len(tag) <= 21 else ""


def plan_hashtags(spec: CampaignSpec, subject: str = "", max_total: int = DEFAULT_MAX_HASHTAGS) -> Dict[str, Any]:
    """Extra hashtags to add after the ones the brief requires."""
    existing = [t for t in spec.disclosure + spec.required_hashtags]
    result: Dict[str, Any] = {
        "required": list(spec.required_hashtags),
        "disclosure": list(spec.disclosure),
        "extra": [],
        "reason": "",
        "max_total": max_total,
    }
    if spec.no_other_hashtags:
        result["reason"] = "the brief allows only the disclosure tag"
        return result
    budget = max_total - len(existing)
    if budget <= 0:
        result["reason"] = f"the brief already requires {len(existing)} hashtag(s)"
        return result

    blocked = {t.lower() for t in existing} | {b.lower() for b in spec.banned_words} | SPAM_TAGS
    context = _context(spec)
    niche: List[str] = []
    own = subject_tag(subject)
    if own:
        niche.append(own)
    for pattern, tags in NICHE_TAGS:
        if re.search(rf"\b(?:{pattern})", context):  # word start, so "dj" does not match inside "adjust"
            niche += tags
            break
    broad = next((tag for pattern, tag in BROAD_TAGS if re.search(rf"\b(?:{pattern})", context)), "")

    chosen: List[str] = []
    for tag in niche[:3] + ([broad] if broad else []):
        low = tag.lower()
        if low in blocked or any(low == c.lower() for c in chosen):
            continue
        chosen.append(tag)
    # at most two niche tags and one broad tag, inside the budget
    picked_niche = [t for t in chosen if t != broad][:2]
    picked = picked_niche + ([broad] if broad and broad in chosen else [])
    result["extra"] = picked[:budget]
    if not result["extra"]:
        result["reason"] = "no relevant extra tag found"
    return result


def next_slots(now_utc: datetime, tz_name: str, days: int = 3) -> List[Dict[str, str]]:
    """The next posting times in a time zone, as local and UTC strings."""
    try:
        zone = ZoneInfo(tz_name)
    except ZoneInfoNotFoundError:
        return []
    now_local = now_utc.astimezone(zone)
    slots: List[Dict[str, str]] = []
    day = now_local.date()
    while len(slots) < days and (day - now_local.date()).days < days + 3:
        hour = WEEKEND_POST if day.weekday() >= 5 else WEEKDAY_POST
        local = datetime.combine(day, hour, tzinfo=zone)
        if local.astimezone(timezone.utc) > now_utc:
            slots.append(
                {
                    "weekday": local.strftime("%A"),
                    "local": local.strftime("%Y-%m-%d %H:%M"),
                    "utc": local.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%MZ"),
                }
            )
        day += timedelta(days=1)
    return slots


def posting_windows(regions: List[str], now_utc: datetime, days: int = 3) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for region in regions:
        for tz_name, label in REGION_TZ.get(region, []):
            out.append({"region": region, "label": label, "timezone": tz_name, "slots": next_slots(now_utc, tz_name, days)})
    return out


def build_reach_plan(
    spec: CampaignSpec,
    subject: str = "",
    now_utc: Optional[datetime] = None,
    regions: Optional[List[str]] = None,
    max_hashtags: int = DEFAULT_MAX_HASHTAGS,
) -> Dict[str, Any]:
    now = now_utc or datetime.now(timezone.utc)
    codes = target_regions(spec, regions)
    named_by_brief = bool(spec.target_regions) and not regions
    notes = [
        "Captions and on-screen text are in English.",
        f"Keep hashtags to {max_hashtags} or fewer. Piles of tags break briefs that ask for relevant tags only.",
    ]
    if spec.tier1_percent:
        notes.append(f"The brief needs {spec.tier1_percent:g}%+ of viewers from its target countries. Check your analytics.")
    return {
        "caption_language": "en",
        "regions": codes,
        "regions_source": "named by the brief" if named_by_brief else "default Tier 1 markets",
        "platforms": spec.platforms,
        "hashtags": plan_hashtags(spec, subject, max_hashtags),
        "posting_windows": posting_windows(codes, now),
        "notes": notes,
        "basis": BASIS,
    }
