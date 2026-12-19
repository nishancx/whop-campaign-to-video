"""Find footage when a brief supplies none.

Steps: turn the brief into search queries, search the providers, rank what they return, and download
the best few. Only free providers that need no account or API key are used: YouTube search through
yt-dlp, and web search through DuckDuckGo, whose result pages are then read for video links. Every file that is used is written to `sources.json` with where it came from,
so the user can review and credit the sources later. Licences are NOT checked here.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import html as html_lib
import json
import logging
import math
import re
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, unquote, urljoin, urlparse

from . import download, stories
from .llm import LLMClient, LLMError, ask_json, parse_json_object
from .models import CampaignSpec

log = logging.getLogger(__name__)

MIN_HEIGHT = 720  # the briefs reject blurry or stretched footage
MIN_SECONDS = 10.0
MAX_SECONDS = 1800.0  # a half-hour video is too big to be worth it
IDEAL_SECONDS = 90.0
MONTAGE_IDEAL_SECONDS = 420.0  # a story montage is cut from a long compilation of one show or character
MONTAGE_MIN_SECONDS = 90.0
DEFAULT_PER_QUERY = 8
DEFAULT_MAX_BYTES = 300 * 1024 * 1024  # smaller than a brief's own footage: this is a search, not a library

# Official studio, streamer and clip channels. Their clips are real productions in full resolution.
STUDIO_CHANNELS = [
    "netflix", "WarnerBros", "UniversalPictures", "SonyPictures", "ParamountPictures", "HBO", "primevideo",
    "20thCenturyStudios", "LionsgateMovies", "A24", "appletv", "hulu", "paramountplus", "DisneyPlus", "NBC", "WarnerBrosEntertainment",
]
DEFAULT_STUDIOS = 8  # how many of them one search asks
STUDIO_QUERIES = 2  # and with how many search phrases
# Clip channels that burn their logo into the picture. The briefs reject watermarked clips, so these rank low.
WATERMARKED_CHANNELS = ("movieclips", "fandango", "filmselect", "rotten tomatoes", "clipzone", "binge society", "zero media")
CLIP_CHANNELS = ("netflix", "warner bros", "hbo", "a24", "universal pictures",
                 "sony pictures", "paramount", "20th century", "lionsgate", "prime video", "apple tv", "hulu", "disney", "nbc")

# Words that say a video is AI-generated. A video that does not say so cannot be told apart this way.
AI_MARKERS = re.compile(
    r"\bai[- ]generated\b|\bgenerated (?:by|with|using) ai\b|\bmade (?:with|by|using) ai\b|\bcreated (?:with|by|using) ai\b|\bai[- ]made\b|\bai video\b|\bai film\b|\bai movie\b"
    r"|\bsora\b|\bveo ?[23]?\b|\brunway(?:ml)?\b|\bkling\b|\bhailuo\b|\bminimax\b|\bhiggsfield\b|\bseedance\b|\bpika labs\b|\bluma dream\b|\bmidjourney\b|\bstable diffusion\b"
    r"|\btext[- ]to[- ]video\b|\bsynthetic (?:media|video)\b|\bdeepfake\b|#ai\b|#aivideo\b|#aiart\b|#sora\b|#veo\b",
    re.I,
)
# Words in a title that usually mean the video is not a clean source.
BAD_WORDS = (
    "reaction", "review", "reacts", "compilation", "tiktok", "slowed", "sped up", "speed up", "remix",
    "nightcore", "reupload", "re-upload", "cover", "tutorial", "how to", "explained", "ranking", "top 10",
    "full movie", "full episode", "livestream", "live stream", "#shorts", "edit",
)
# Promotional cuts are not scenes. They count against a result unless the search asked for them.
PROMO_WORDS = ("trailer", "teaser", "official promo", "behind the scenes", "interview", "press conference", "featurette", "sneak peek")

# Footage for these audiences is English-language and American. Other languages and regional channels rank low.
FOREIGN = re.compile(
    r"\b(?:hindi|india|indian|bollywood|tamil|telugu|malayalam|kannada|bengali|bangla|punjabi|urdu|pakistani|nepali|sinhala|korean|kdrama|k-drama|"
    r"japanese|chinese|cantonese|mandarin|thai|vietnamese|indonesian|turkish|arabic|persian|russian|spanish|espa[nñ]ol|latino|portugu[eê]s|brazil|"
    r"german|deutsch|french|fran[cç]ais|italian|italiano|dubbed|sub indo|eng ?sub|english subtitles?)\b",
    re.I,
)


def foreign(text: str) -> bool:
    """True when the text names another language or region, or is mostly not Latin script."""
    if FOREIGN.search(text or ""):
        return True
    letters = [ch for ch in (text or "") if ch.isalpha()]
    return bool(letters) and sum(1 for ch in letters if ord(ch) > 0x24F) / len(letters) > 0.3


# A montage source must be a compilation of scenes. Single episodes, interviews and similar videos are not.
MONTAGE_WORDS = ("compilation", "scenes", "moments", "montage", "tribute", "clips")
MONTAGE_BAD_WORDS = ("episode", "interview", "documentary", "news", "highlights", "bloopers", "behind the scenes", "making of", "recap", "explained", "podcast", "stream", "live", "tour", "match", "game", "gameplay", "music video")

# Themes: a pattern on the brief, the scenes to look for, and short on-screen lines that fit it.
THEMES: List[Dict[str, Any]] = [
    {
        "name": "grief",
        "pattern": r"goodbye|lost someone|losing someone|grief|passed away|heaven|funeral|miss(?:ing)? (?:you|him|her)|isn'?t coming back|remember(?:ing)? someone|voicemail",
        "queries": [
            "final goodbye movie scene",
            "character remembering someone they lost movie scene",
            "emotional funeral scene movie",
            "tv show emotional goodbye scene",
            "he realizes she is gone movie scene",
            "sad crying scene cinematic",
        ],
        # No show or film is named here: the search finds them. Compilations cover many titles, and a source that was
        # used before is left out, so each run can bring a different mix of TV and movies.
        "montage": [
            "saddest tv show scenes compilation",
            "most emotional movie scenes ever compilation",
            "heartbreaking tv series goodbye scenes compilation",
            "movie scenes about losing someone you love compilation",
            "tv characters crying over a loss emotional scenes compilation",
            "emotional movie goodbye scenes compilation",
        ],
        "lines": [
            "I still have your voicemail.",
            "I almost called you today.",
            "I wish I could tell you this.",
            "Some goodbyes never end.",
        ],
    },
    {
        "name": "romance",
        "pattern": r"\blove\b|couple|romance|romantic|kiss|wedding|breakup",
        "queries": ["romantic movie scene", "couple reunion movie scene", "emotional love confession movie scene", "wedding scene movie cinematic"],
        "lines": [],
    },
    {
        "name": "motivation",
        "pattern": r"\bgym\b|workout|training|motivation|athlete|discipline",
        "queries": ["athlete training motivation cinematic", "boxing training montage movie scene", "never give up motivational movie scene"],
        "lines": [],
    },
    {
        "name": "holiday",
        "pattern": r"christmas|holiday|santa|new year|\bnye\b",
        "queries": ["christmas movie scene family", "cozy christmas cinematic footage", "new year countdown celebration crowd cinematic"],
        "lines": [],
    },
    {
        "name": "party",
        "pattern": r"party|nightclub|\bclub\b|\brave\b|festival|\bedm\b",
        "queries": ["festival crowd lights cinematic", "concert crowd confetti cinematic", "nightclub dancing crowd cinematic"],
        "lines": [],
    },
    {
        "name": "travel",
        "pattern": r"travel|nature|beach|mountain|\bocean\b|sunset",
        "queries": ["cinematic nature drone footage 4k", "sunset ocean cinematic footage", "mountain landscape cinematic footage"],
        "lines": [],
    },
]


@dataclass
class Found:
    """One search result."""

    provider: str  # youtube | web
    id: str
    url: str  # a video page link, or a direct file link
    title: str = ""
    channel: str = ""
    duration: float = 0.0
    views: int = 0
    width: int = 0
    height: int = 0
    query: str = ""
    tags: List[str] = field(default_factory=list)
    position: int = 0  # place in the search results, 0 is the first
    snippet: str = ""
    description: str = ""
    ai_markers: List[str] = field(default_factory=list)
    official: bool = False  # found in an official studio or streamer channel
    score: float = 0.0
    language: str = ""  # the video's language code, when the site says it


# ---------------------------------------------------------------- queries


def matching_themes(spec: CampaignSpec) -> List[Dict[str, Any]]:
    text = " ".join([spec.name, spec.description, " ".join(spec.categories), " ".join(spec.rejection_rules)]).lower()
    return [t for t in THEMES if re.search(t["pattern"], text)]


def theme_lines(spec: CampaignSpec) -> List[str]:
    """Short, gentle on-screen lines that suit the brief's theme. Empty when no theme has any."""
    lines: List[str] = []
    for theme in matching_themes(spec):
        lines += theme["lines"]
    return lines


def montage_queries(spec: CampaignSpec, limit: int = 6) -> List[str]:
    """Search phrases for a long compilation of one English-language show or character."""
    queries: List[str] = []
    for theme in matching_themes(spec):
        queries += theme.get("montage", [])
    return queries[:limit] or make_queries(spec, limit)


def make_queries(spec: CampaignSpec, limit: int = 6) -> List[str]:
    """Search phrases from the brief, without any LLM. Themes first, then the subject."""
    queries: List[str] = []
    for theme in matching_themes(spec):
        queries += theme["queries"]
    text = f"{spec.name} {spec.description}".lower()
    film = bool(re.search(r"\btv\b|\bfilm\b|\bmovie|\bscene", text))
    subject = re.sub(r"\([^)]*\)", " ", spec.name)
    subject = re.sub(r"[^\w\s']", " ", subject)
    words = [w for w in subject.split() if w.lower() not in {"clip", "clips", "clipping", "edits", "edit", "campaign", "the"}]
    if not queries:
        base = " ".join(words[:4]).strip()
        category = spec.categories[0] if spec.categories else ""
        queries = [q for q in (f"{base} cinematic footage" if base else "", f"{category} cinematic footage" if category else "") if q]
        if film:
            queries.append(f"{category or base} movie scene".strip())
    seen, out = set(), []
    for q in queries:
        key = q.lower()
        if q and key not in seen:
            seen.add(key)
            out.append(q)
    return out[:limit] or ["cinematic footage"]


def llm_queries(spec: CampaignSpec, client: LLMClient, limit: int = 6) -> List[str]:
    """Ask the LLM for search phrases. Raises LLMError when the answer is unusable."""
    system = "You find footage for short videos. Reply with one JSON object only."
    user = json.dumps(
        {
            "campaign": spec.name,
            "brief": spec.description[:400],
            "rules": spec.rejection_rules[:6],
            "task": f"Give up to {limit} YouTube search phrases that find clear, high-quality clips matching the brief.",
            "reply": {"queries": ["short search phrase"]},
        }
    )

    def check(text: str) -> None:
        data = parse_json_object(text)
        items = data.get("queries")
        if not isinstance(items, list) or not any(isinstance(i, str) and i.strip() for i in items):
            raise LLMError("no search phrases in the answer")

    data = parse_json_object(ask_json(client, system, user, check))
    return [q.strip() for q in data["queries"] if isinstance(q, str) and q.strip()][:limit]


def ai_markers(text: str) -> List[str]:
    """Words in the text that say the video is AI-generated."""
    return sorted({m.group(0).lower().strip() for m in AI_MARKERS.finditer(text or "")})


# ---------------------------------------------------------------- ranking


def _words(text: str) -> List[str]:
    return [w for w in re.findall(r"[a-z0-9']+", text.lower()) if len(w) > 2]


def score(c: Found, used: Optional[set] = None, min_seconds: float = MIN_SECONDS, montage: bool = False, english: bool = True, real: bool = True, reject: Optional[List[str]] = None, require: Optional[List[str]] = None, mood: Optional[List[str]] = None) -> float:
    """Higher is better. Excluded results score minus infinity."""
    if used and c.id in used:
        return -math.inf
    if real and (c.ai_markers or ai_markers(c.title + " " + c.snippet + " " + " ".join(c.tags))):
        return -math.inf  # the rules say real footage only
    if reject and any(re.search(rf"\b{re.escape(w)}\b", c.title.lower()) for w in reject):
        return -math.inf  # the rules name words that mark a video as the wrong kind of source (reactions, reviews, edits)
    if require and not any(w in c.title.lower() for w in require):
        return -math.inf  # the rules want a compilation of scenes, and the title does not say it is one
    if mood and not any(re.search(rf"\b{re.escape(w)}\b", c.title.lower()) for w in mood):
        return -math.inf  # the rules want a source that shows the brief's mood
    d = c.duration or 0.0
    if d and (d < min_seconds or d > MAX_SECONDS):
        return -math.inf
    s = 0.0
    if d:
        ideal = MONTAGE_IDEAL_SECONDS if montage else IDEAL_SECONDS
        s += 2.0 - abs(math.log(d / ideal)) * 0.5  # clips near the ideal length are the sweet spot
    title = c.title.lower()
    qwords = set(_words(c.query))
    if qwords:
        s += 3.0 * len(qwords & set(_words(c.title + " " + c.snippet + " " + " ".join(c.tags)))) / len(qwords)
    s += max(0.0, 1.5 - 0.15 * c.position)  # the search engine's own ordering is a signal too
    if c.views > 0:
        s += min(3.0, math.log10(c.views + 1) / 2.5)
    if montage:
        if not any(w in title for w in MONTAGE_WORDS):
            s -= 4.0  # not a compilation of scenes
        s -= 3.0 * sum(1 for w in MONTAGE_BAD_WORDS if re.search(rf"\b{re.escape(w)}", title) and w not in c.query.lower())
    if c.official and not montage:
        s += 2.0
    elif montage:
        pass  # an official channel's single upload is no better than a fan's compilation here
    elif c.channel and any(name in c.channel.lower() for name in CLIP_CHANNELS):
        s += 1.5
    if any(name in (c.channel + " " + c.title).lower() for name in WATERMARKED_CHANNELS):
        s -= 4.0
    if c.height >= 1080 or c.width >= 1080:
        s += 1.0
    s -= 2.0 * sum(1 for bad in BAD_WORDS if bad in title and not (montage and bad == "compilation"))
    if english and (foreign(c.title + " " + c.channel + " " + " ".join(c.tags)) or (c.language and not c.language.lower().startswith("en"))):
        s -= 8.0  # the rules say English and American content only
    if qwords and not (qwords & set(_words(c.title + " " + c.snippet))):
        s -= 3.0  # nothing in common with the search
    s -= 4.0 * sum(1 for w in PROMO_WORDS if w in title and w not in c.query.lower())
    return s


def rank(results: List[Found], used: Optional[set] = None, min_seconds: float = MIN_SECONDS, montage: bool = False, english: bool = True, real: bool = True, reject: Optional[List[str]] = None, require: Optional[List[str]] = None, mood: Optional[List[str]] = None) -> List[Found]:
    """Drop repeats and excluded results, score the rest, best first."""
    best: Dict[str, Found] = {}
    for item in results:
        item.score = score(item, used, min_seconds, montage, english, real, reject, require, mood)
        if item.score == -math.inf:
            continue
        key = f"{item.provider}:{item.id}"
        if key not in best or item.score > best[key].score:
            best[key] = item
    return sorted(best.values(), key=lambda f: (-f.score, f.title))


# ---------------------------------------------------------------- providers

JsonGetter = Callable[[str, Dict[str, str]], Dict[str, Any]]
Runner = Callable[[List[str]], str]


def _get_json(url: str, headers: Dict[str, str]) -> Dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": "campaign-to-video/0.1", **headers})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8", "replace"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise SourcingError(f"request to {url.split('?')[0]} failed: {exc}") from exc


def _run(cmd: List[str]) -> str:
    try:
        try:
            return subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=120).stdout
        except subprocess.CalledProcessError as exc:
            retry = download.with_login(cmd, str(exc.stderr))
            if retry is None:
                raise
            return subprocess.run(retry, capture_output=True, text=True, check=True, timeout=120).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        stderr = getattr(exc, "stderr", "") or ""
        raise SourcingError(f"search failed: {exc} {stderr[-200:]}") from exc


class SourcingError(Exception):
    """Raised when a provider cannot search."""


def youtube_search(query: str, per_query: int = DEFAULT_PER_QUERY, runner: Optional[Runner] = None) -> List[Found]:
    """Search YouTube with yt-dlp (no key, nothing downloaded). One result per line of JSON."""
    base = download._ytdlp_command()
    if not base:
        raise SourcingError("yt-dlp is not installed; YouTube search is unavailable")
    cmd = base + [f"ytsearch{per_query}:{query}", "--flat-playlist", "--dump-json", "--no-warnings", "--socket-timeout", "30", "--geo-bypass-country", "US"]
    out = (runner or _run)(cmd)
    found: List[Found] = []
    for line in out.splitlines():
        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            continue
        vid = data.get("id")
        if not vid or data.get("live_status") in ("is_live", "is_upcoming"):
            continue
        found.append(
            Found(
                "youtube", str(vid), f"https://www.youtube.com/watch?v={vid}", str(data.get("title") or ""),
                str(data.get("channel") or data.get("uploader") or ""), float(data.get("duration") or 0),
                int(data.get("view_count") or 0), 0, 0, query,
            )
        )
    return found


_HOST_SKIP = ("instagram.com", "facebook.com", "tiktok.com", "twitter.com", "x.com", "pinterest.", "linkedin.com", "reddit.com", "amazon.", "netflix.com")
_YT_PATTERNS = (
    re.compile(r"(?:youtube(?:-nocookie)?\.com/(?:embed/|shorts/)|youtu\.be/)([\w-]{11})"),
    re.compile(r"youtube\.com/watch\?(?:[^\"'\s<>]*&)?v=([\w-]{11})"),
)
_OTHER_VIDEO = re.compile(
    r"https?://(?:www\.|player\.)?(?:vimeo\.com/(?:video/)?\d{5,}|dailymotion\.com/(?:embed/)?video/[\w]+|dai\.ly/[\w]+)",
    re.I,
)
_FILE_LINK = re.compile(r"""(?:src|href|content)=["']([^"']+?\.(?:mp4|webm|mov|m4v)(?:\?[^"']*)?)["']""", re.I)
_PAGE_LIMIT = 400_000


def _page_text(url: str, fetcher: Optional[Callable[[str], str]] = None) -> str:
    """The start of a web page, as text. Empty when it is not a readable page."""
    if fetcher is not None:
        return fetcher(url)
    req = urllib.request.Request(url, headers={"User-Agent": _BROWSER_UA, "Accept": "text/html"})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            if "html" not in (resp.headers.get("Content-Type") or "").lower():
                return ""
            return resp.read(_PAGE_LIMIT).decode("utf-8", "replace")
    except (urllib.error.URLError, TimeoutError, ValueError):
        return ""


_BROWSER_UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Safari/605.1.15"


def _web_id(url: str) -> str:
    return hashlib.sha1(url.encode("utf-8")).hexdigest()[:12]


def video_links(page: str, base_url: str) -> List[str]:
    """Video links found inside a web page: embeds, direct files and known video sites."""
    links: List[str] = []
    for pattern in _YT_PATTERNS:
        links += [f"https://www.youtube.com/watch?v={vid}" for vid in pattern.findall(page)]
    links += [m.group(0) for m in _OTHER_VIDEO.finditer(page)]
    for raw in _FILE_LINK.findall(page):
        links.append(urljoin(base_url, html_lib.unescape(raw)))
    seen, out = set(), []
    for link in links:
        if link not in seen:
            seen.add(link)
            out.append(link)
    return out


def _title_of(page: str) -> str:
    match = re.search(r"<title[^>]*>(.*?)</title>", page, re.S | re.I)
    return html_lib.unescape(re.sub(r"\s+", " ", match.group(1))).strip()[:120] if match else ""


def parse_ddg_lite(page: str) -> List[Tuple[str, str, str]]:
    """(title, url, snippet) for each result on a DuckDuckGo lite page."""
    results: List[Tuple[str, str, str]] = []
    for match in re.finditer(r"""<a [^>]*href=["']([^"']+)["'][^>]*class=["']result-link["'][^>]*>(.*?)</a>""", page, re.S):
        url = html_lib.unescape(match.group(1))
        if "uddg=" in url:
            target = parse_qs(urlparse(url).query).get("uddg", [""])[0]
            url = unquote(target) or url
        if url.startswith("//"):
            url = "https:" + url
        title = html_lib.unescape(re.sub(r"<[^>]+>", "", match.group(2))).strip()
        tail = page[match.end(): match.end() + 2500]
        snippet = re.search(r"""class=["']result-snippet["'][^>]*>(.*?)</td>""", tail, re.S)
        text = html_lib.unescape(re.sub(r"<[^>]+>", "", snippet.group(1))).strip() if snippet else ""
        if url.startswith("http"):
            results.append((title, url, re.sub(r"\s+", " ", text)))
    return results


def _ddg_lite(query: str) -> str:
    data = urllib.parse.urlencode({"q": query, "kl": "us-en"}).encode()
    req = urllib.request.Request("https://lite.duckduckgo.com/lite/", data=data, headers={"User-Agent": _BROWSER_UA, "Accept-Language": "en-US,en;q=0.9"})
    try:
        with urllib.request.urlopen(req, timeout=25) as resp:
            if resp.status != 200:
                raise SourcingError(f"the search page answered {resp.status}")
            return resp.read().decode("utf-8", "replace")
    except (urllib.error.URLError, TimeoutError) as exc:
        raise SourcingError(f"web search failed: {exc}") from exc


def web_search(
    query: str,
    per_query: int = DEFAULT_PER_QUERY,
    search_page: Optional[Callable[[str], str]] = None,
    page_fetcher: Optional[Callable[[str], str]] = None,
    max_pages: int = 4,
    pause: float = 1.0,
) -> List[Found]:
    """Web search with DuckDuckGo lite (no key). Video links in the results are used as they are; other
    result pages are opened (a few of them) to find videos inside. Nothing is downloaded here."""
    query_text = query if "video" in query.lower() else f"{query} video"
    page = (search_page or _ddg_lite)(query_text)
    results = parse_ddg_lite(page)[: max(per_query, 3)]
    found: List[Found] = []
    opened = 0
    for position, (title, url, snippet) in enumerate(results):
        host = (urlparse(url).hostname or "").lower()
        if any(bad in host for bad in _HOST_SKIP):
            continue
        direct = video_links(url, url) if _is_video_url(url) else []
        links = direct or []
        page_title = title
        if not links:
            if opened >= max_pages:
                continue
            opened += 1
            body = _page_text(url, page_fetcher)
            links = video_links(body, url)[:3]
            page_title = title or _title_of(body)
        for link in links:
            found.append(_found_from_link(link, page_title, snippet, query, position))
    if pause and search_page is None:
        time.sleep(pause)  # be gentle with a free service
    return found


def _is_video_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    path = urlparse(url).path
    return bool(
        any(p.search(url) for p in _YT_PATTERNS)
        or _OTHER_VIDEO.match(url)
        or re.search(r"\.(?:mp4|webm|mov|m4v)$", path, re.I)
        or host.endswith(("dropbox.com",))
    )


def _found_from_link(link: str, title: str, snippet: str, query: str, position: int) -> Found:
    for pattern in _YT_PATTERNS:
        match = pattern.search(link)
        if match:
            vid = match.group(1)
            return Found("youtube", vid, f"https://www.youtube.com/watch?v={vid}", title, "", 0.0, 0, 0, 0, query, [], position, snippet)
    return Found("web", _web_id(link), link, title, urlparse(link).hostname or "", 0.0, 0, 0, 0, query, [], position, snippet)


def studios_search(
    query: str,
    per_query: int = DEFAULT_PER_QUERY,
    runner: Optional[Runner] = None,
    channels: Optional[List[str]] = None,
) -> List[Found]:
    """Search inside official studio and streamer channels on YouTube (no key, nothing downloaded)."""
    base = download._ytdlp_command()
    if not base:
        raise SourcingError("yt-dlp is not installed; channel search is unavailable")
    handles = (channels or STUDIO_CHANNELS)[:DEFAULT_STUDIOS] if channels is None else channels

    def one(handle: str) -> List[Found]:
        cmd = base + [
            f"https://www.youtube.com/@{handle}/search?query={urllib.parse.quote_plus(query)}",
            "--flat-playlist", "--playlist-end", "3", "--dump-json", "--no-warnings", "--socket-timeout", "20", "--geo-bypass-country", "US",
        ]
        try:
            out = (runner or _run)(cmd)
        except SourcingError as exc:
            log.debug("channel @%s: %s", handle, exc)
            return []
        rows: List[Found] = []
        for line in out.splitlines():
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            vid = data.get("id")
            if not vid or data.get("live_status") in ("is_live", "is_upcoming"):
                continue
            rows.append(
                Found("youtube", str(vid), f"https://www.youtube.com/watch?v={vid}", str(data.get("title") or ""),
                      str(data.get("channel") or handle), float(data.get("duration") or 0), int(data.get("view_count") or 0),
                      0, 0, query, [f"@{handle}"], 0, "", "", [], True)
            )
        return rows

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        return [item for rows in pool.map(one, handles) for item in rows]


def tudum_search(query: str, per_query: int = DEFAULT_PER_QUERY, search_page: Optional[Callable[[str], str]] = None) -> List[Found]:
    """Netflix Tudum video pages found through web search (no key). They are recorded from the page when chosen."""
    page = (search_page or _ddg_lite)(f"site:netflix.com/tudum/videos {query}")
    found: List[Found] = []
    for position, (title, url, snippet) in enumerate(parse_ddg_lite(page)):
        if not download.is_page_video(url):
            continue
        slug = urlparse(url).path.rstrip("/").split("/")[-1]
        found.append(Found("tudum", slug, url, re.sub(r"\s*[|\-–]\s*Netflix.*$", "", title).strip(), "Netflix Tudum", 0, 0, 0, 0, query, [], position, snippet, "", [], True))
    return found[:per_query]


PROVIDER_QUERY_LIMIT = {"studios": STUDIO_QUERIES, "tudum": 2}  # channel search is the slowest, so it uses the first phrases only
PROVIDERS = {"youtube": youtube_search, "studios": studios_search, "tudum": tudum_search, "web": web_search}


def available_providers() -> List[str]:
    """Providers that can run now. Web search needs no tool; YouTube search needs yt-dlp; Tudum needs Chrome."""
    from . import capture

    return (["youtube", "studios"] if download._ytdlp_command() else []) + (["tudum"] if capture.find_chrome() else []) + ["web"]


def search_all(queries: List[str], providers: Optional[List[str]] = None, per_query: int = DEFAULT_PER_QUERY) -> List[Found]:
    """Run every query on every provider. A provider that fails is skipped, not fatal."""
    results: List[Found] = []
    for name in providers or available_providers():
        search = PROVIDERS.get(name)
        if search is None:
            continue
        for query in queries[: PROVIDER_QUERY_LIMIT.get(name, len(queries))]:
            try:
                results += search(query, per_query)
            except SourcingError as exc:
                log.warning("%s search for %r failed: %s", name, query, exc)
                break  # the same provider will most likely fail for every query
    return results


# ---------------------------------------------------------------- finding and downloading


def drop_copies(items: List[Found]) -> List[Found]:
    """Leave out re-uploads of a scene: nearly the same length and mostly the same title words."""
    kept: List[Found] = []
    for item in items:
        words = set(_words(item.title))
        if any(
            item.duration and abs(item.duration - other.duration) <= 2 and len(words & set(_words(other.title))) >= 0.6 * max(len(words), 1)
            for other in kept
        ):
            continue
        kept.append(item)
    return kept


def find_footage(
    spec: CampaignSpec,
    folder: Path,
    count: int,
    llm: Optional[LLMClient] = None,
    queries: Optional[List[str]] = None,
    providers: Optional[List[str]] = None,
    used: Optional[set] = None,
    max_bytes: int = DEFAULT_MAX_BYTES,
    per_query: int = DEFAULT_PER_QUERY,
    searcher: Optional[Callable[[List[str], Optional[List[str]], int], List[Found]]] = None,
    downloader: Optional[Callable[[Found, Path, int], List[Path]]] = None,
    inspector: Optional[Callable[[Found], Found]] = None,
    blocked_wait: float = 45.0,
    montage: bool = False,
    rules: Optional[Dict[str, Any]] = None,
    work: Optional[stories.Work] = None,
    verifier: Optional[Callable[[Path], Optional[str]]] = None,
    screen: Optional[Callable[[List[Found]], List[Found]]] = None,
    precheck: Optional[Callable[[Found], Optional[str]]] = None,
) -> List[Dict[str, Any]]:
    """Search, rank and download up to `count` clips into `folder`. Returns a record for each file saved.

    `rules` are the plan's source rules (see guidelines.py): English only, real footage only, the lowest picture
    height, the lowest view count. This function applies them and makes no choices of its own. `work` limits the
    search to one movie or series. `verifier` looks at each download and returns a reason to reject it.
    """
    rules = rules or {}
    english, real = bool(rules.get("english_us_only", True)), bool(rules.get("real_footage_only", True))
    heights = list(dict.fromkeys([int(rules.get("min_height") or MIN_HEIGHT), int(rules.get("fallback_min_height") or rules.get("min_height") or MIN_HEIGHT)]))
    min_views = int(rules.get("min_views") or 0)
    if montage and not providers and download._ytdlp_command():
        providers = ["youtube"]  # a montage is cut from one long video, so short-scene providers do not help
    if not queries and work:
        queries = stories.story_queries(work)
    if not queries and montage:
        queries = montage_queries(spec)
    if not queries:
        if llm is not None:
            try:
                queries = llm_queries(spec, llm)
                log.info("search phrases written by %s", getattr(llm, "last_provider", "the LLM") or "the LLM")
            except LLMError as exc:
                log.warning("LLM search phrases unusable, using rule-based ones: %s", exc)
        queries = queries or make_queries(spec)
    log.info("looking for footage: %s", "; ".join(queries))
    pool = (searcher or search_all)(queries, providers, per_query)
    ranked = rank(pool, used, float(rules.get("min_source_seconds") or MONTAGE_MIN_SECONDS) if montage else float(rules.get("min_scene_seconds") or max(spec.min_len or 0.0, MIN_SECONDS)), montage, english, real, list(rules.get("reject_words") or []), list(rules.get("require_any_words") or []), list(rules.get("require_mood_words") or []))
    if work:
        ranked = [r for r in ranked if stories.title_matches(r.title, work.title)]  # every shot must come from this one title
    if not montage and rules.get("max_scene_seconds"):
        ranked = drop_copies([r for r in ranked if not r.duration or r.duration <= float(rules["max_scene_seconds"])])
    if screen and ranked:
        ranked = screen(ranked)  # an advisor may reorder and drop; it cannot add anything the rules removed
    if not ranked:
        raise SourcingError("the search found no usable footage; give a search with --queries or supply clips")
    folder.mkdir(parents=True, exist_ok=True)
    records: List[Dict[str, Any]] = []
    inspected: Dict[str, Found] = {}
    for min_height in heights:
        attempts = 0
        for item in ranked:
            if len(records) >= count or attempts >= count * 3:
                break
            if item.id in inspected and item.id in {r["id"] for r in records}:
                continue
            attempts += 1
            if inspector is not None or downloader is None:
                item = inspected.get(item.id) or (inspector or inspect)(item)
                inspected[item.id] = item
                if real and item.ai_markers:
                    log.warning("skipping %s: it says it is AI-generated (%s)", item.title[:50] or item.id, ", ".join(item.ai_markers))
                    continue
                if english and item.language and not item.language.lower().startswith("en"):
                    log.warning("skipping %s: its language is %s, and the rules say English footage only", item.title[:50] or item.id, item.language)
                    continue
                grade = picture_grade(item.width, item.height)
                if grade and grade < min_height:
                    log.warning("skipping %s: only %dp, the rules ask for %dp or better", item.title[:50] or item.id, grade, min_height)
                    continue
                if min_views and item.views and item.views < min_views:
                    log.warning("skipping %s: only %d views, so it is probably not a well-made compilation", item.title[:50] or item.id, item.views)
                    continue
            reason = precheck(item) if precheck else None
            if reason:
                log.warning("not downloading %s: %s", item.title[:50] or item.id, reason)
                continue
            try:
                try:
                    files = (downloader or _download)(item, folder, max_bytes)
                except download.DownloadError as exc:
                    if "not a bot" not in str(exc) or not blocked_wait:
                        raise
                    # YouTube rate-limits bursts of requests. Wait, then try the same video once more.
                    log.warning("YouTube asked for a pause; waiting %.0fs", blocked_wait)
                    time.sleep(blocked_wait)
                    files = (downloader or _download)(item, folder, max_bytes)
            except download.DownloadError as exc:
                log.warning("skipping %s: %s", item.title[:50] or item.id, exc)
                continue
            kept = []
            for path in files:
                reason = verifier(path) if verifier else None
                if reason:
                    log.warning("rejecting %s: %s", item.title[:50] or item.id, reason)
                    path.unlink(missing_ok=True)
                    continue
                kept.append(path)
            for path in kept:
                records.append({**asdict(item), "file": path.name, "licence": "not checked", "real_footage": "not AI-labelled; not verified by eye"})
                log.info("got %s (%s, score %.1f)", path.name, item.provider, item.score)
        if records:
            break
    _write_sources(folder, records)
    if not records:
        raise SourcingError("none of the best search results could be used")
    return records


def picture_grade(width: int, height: int) -> int:
    """The "p" grade of a picture. A wide film frame such as 1920x800 counts as 1080p, by its width."""
    return max(int(height or 0), int(width or 0) * 9 // 16)


SAMPLE_SECONDS = 15
SAMPLE_AT = (0.15, 0.4, 0.6, 0.8)  # where in the video the pieces are taken


def download_samples(item: Found, folder: Path, runner: Optional[Runner] = None) -> List[Path]:
    """Fetch a few short pieces of a video (not the whole file). yt-dlp does the fetching, so the same
    access, including your login when allowed, applies as for a full download. [] if it cannot be done."""
    base = download._ytdlp_command()
    cand = download.classify(item.url, allow_any_host=(item.provider == "web"))
    if not base or cand.kind not in ("youtube", "ytdlp") or item.duration < SAMPLE_SECONDS * len(SAMPLE_AT) * 2:
        return []
    sections: List[str] = []
    for share in SAMPLE_AT:
        start = int(item.duration * share)
        sections += ["--download-sections", f"*{start}-{start + SAMPLE_SECONDS}"]
    cmd = base + sections + [
        "--no-playlist", "--no-warnings", "--socket-timeout", "20", "--geo-bypass-country", "US",
        "-f", "bv*[height<=1080]/b[height<=1080]", "-o", str(folder / "piece-%(section_start)s.%(ext)s"), item.url,
    ]
    try:
        (runner or _run)(cmd)
    except SourcingError as exc:
        log.warning("could not fetch samples of %s: %s", item.title[:50] or item.id, str(exc)[-160:])
    return sorted(p for p in folder.glob("piece-*") if p.suffix.lower() in download.VIDEO_EXTS)


def inspect(item: Found, runner: Optional[Runner] = None) -> Found:
    """Read a video's full details (description, tags, best resolution) before downloading it.
    A video that cannot be inspected is returned unchanged."""
    base = download._ytdlp_command()
    cand = download.classify(item.url, allow_any_host=(item.provider == "web"))
    if not base or cand.kind not in ("youtube", "ytdlp"):
        return item
    cmd = base + ["--skip-download", "--dump-json", "--no-warnings", "--socket-timeout", "20", "--geo-bypass-country", "US", item.url]
    try:
        data = json.loads((runner or _run)(cmd).strip().splitlines()[-1])
    except (SourcingError, json.JSONDecodeError, IndexError) as exc:
        log.debug("could not inspect %s: %s", item.url, exc)
        return item
    item.description = str(data.get("description") or "")[:2000]
    item.tags = list(dict.fromkeys(item.tags + [str(t) for t in (data.get("tags") or [])]))
    item.height = max([int(f.get("height") or 0) for f in data.get("formats", [])] or [0]) or item.height
    item.width = max([int(f.get("width") or 0) for f in data.get("formats", [])] or [0]) or item.width
    item.duration = float(data.get("duration") or item.duration)
    item.views = int(data.get("view_count") or item.views)
    item.channel = str(data.get("channel") or data.get("uploader") or item.channel)
    item.ai_markers = ai_markers(" ".join([item.title, item.description, " ".join(item.tags)]))
    item.language = str(data.get("language") or "")
    return item


def _download(item: Found, folder: Path, max_bytes: int) -> List[Path]:
    cand = download.classify(item.url, allow_any_host=(item.provider == "web"))
    if not cand.supported:
        raise download.DownloadError(f"cannot download {item.url[:60]}: {cand.note or cand.kind}")
    return download.download(cand, folder, max_bytes)


def _write_sources(folder: Path, records: List[Dict[str, Any]]) -> None:
    """Keep a list of where footage came from, added to across runs."""
    path = folder / "sources.json"
    old: List[Dict[str, Any]] = []
    if path.is_file():
        try:
            old = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            log.warning("ignoring unreadable %s: %s", path, exc)
    path.write_text(json.dumps(old + records, indent=2, ensure_ascii=False), encoding="utf-8")


def source_for(folder: Path, filename: str) -> Optional[Dict[str, Any]]:
    """The record for a file found by a search, if there is one."""
    path = folder / "sources.json"
    try:
        for record in json.loads(path.read_text(encoding="utf-8")):
            if record.get("file") == filename:
                return record
    except (OSError, json.JSONDecodeError):
        return None
    return None
