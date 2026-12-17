"""Pick ONE movie or TV series for a story montage, from public data and with no API key.

The guidelines say a story edit must come from a single title, so the shots tell one story. This module
finds candidate titles on Wikipedia (its free search API) for the brief's theme, keeps English-language
film and TV titles, and makes the YouTube search phrases for one title at a time. No title is written
in the code: the search finds them, and a title that was used before is left out.
"""

from __future__ import annotations

import json
import logging
import re
import urllib.error
import urllib.parse
import urllib.request
import datetime
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .models import CampaignSpec

log = logging.getLogger(__name__)

WIKI_API = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "campaign-to-video/0.1 (finds film and TV titles for edits)"
ENGLISH = re.compile(r"\b(?:American|British|Canadian|Australian|English|Irish|New Zealand)\b", re.I)
KIND = re.compile(r"\b(film|movie|television series|TV series|miniseries|web series|drama series|sitcom|television drama)\b", re.I)
SKIP_TITLE = re.compile(r"^(?:list of|lists of|category:|template:)|\b(?:characters|season|episodes?|soundtrack|discography|franchise|universe|awards)\b", re.I)
STOP_WORDS = {"the", "a", "an", "of", "and", "in", "on", "to", "for", "with"}

# Search phrases per theme. They describe the kind of story, never a title.
WORK_SEARCHES: Dict[str, List[str]] = {
    "grief": [
        "American drama film about losing a loved one grief",
        "American television drama series grief death of a main character",
        "American coming-of-age drama film grief loss of friend",
        "popular American teen drama television series death of a character",
        "American drama film about a funeral and mourning",
    ],
    "romance": [
        "American romantic drama film heartbreak separation",
        "American romantic drama television series love story",
        "American romance film about lovers reunited",
    ],
    "motivation": [
        "American sports drama film underdog comeback",
        "American sports drama television series training",
    ],
    "holiday": ["American Christmas film family holiday", "American holiday television series family"],
    "party": ["American teen comedy film party", "American musical film festival"],
    "travel": ["American adventure film road trip", "American adventure television series journey"],
    "default": ["popular American drama film emotional", "popular American drama television series emotional"],
}


@dataclass
class Work:
    title: str  # without "(film)" and the like
    kind: str  # "film" or "TV series"
    page: str = ""  # the Wikipedia page title
    popularity: int = 0  # Wikipedia page views over the last months: a free sign of how many people know the title

    @property
    def word(self) -> str:
        return "movie" if self.kind == "film" else "tv series"


def _words(text: str) -> List[str]:
    return [w for w in re.findall(r"[a-z0-9']+", (text or "").lower().replace("’", "'")) if w not in STOP_WORDS]


def title_matches(video_title: str, work_title: str) -> bool:
    """True when every word of the work's title is in the video's title."""
    want = _words(work_title)
    have = set(_words(video_title))
    return bool(want) and all(w in have for w in want)


def clean_title(page_title: str) -> str:
    return re.sub(r"\s*\([^)]*\)\s*$", "", page_title).strip()


def fetch_wiki(query: str, limit: int = 15) -> List[Dict[str, Any]]:
    params = urllib.parse.urlencode({"action": "query", "list": "search", "srsearch": query, "srlimit": limit, "format": "json"})
    req = urllib.request.Request(f"{WIKI_API}?{params}", headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return json.loads(resp.read().decode("utf-8")).get("query", {}).get("search", [])
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        log.warning("title search failed for %r: %s", query, exc)
        return []


PAGEVIEWS = "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user/{page}/monthly/{start}/{end}"


def fetch_popularity(page: str, today: Optional[datetime.date] = None) -> int:
    """Page views of the title's Wikipedia page over about the last two months. 0 if unknown."""
    today = today or datetime.date.today()
    start = (today - datetime.timedelta(days=75)).strftime("%Y%m01")
    url = PAGEVIEWS.format(page=urllib.parse.quote(page.replace(" ", "_"), safe=""), start=start, end=today.strftime("%Y%m01"))
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return sum(int(i.get("views") or 0) for i in json.loads(resp.read().decode("utf-8")).get("items", []))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError) as exc:
        log.debug("no page views for %s: %s", page, exc)
        return 0


def as_work(result: Dict[str, Any]) -> Optional[Work]:
    """A film or TV title from one Wikipedia search result, or None if it is something else."""
    page = str(result.get("title") or "")
    snippet = re.sub(r"<[^>]+>", "", str(result.get("snippet") or ""))
    if not page or SKIP_TITLE.search(page):
        return None
    paren = re.search(r"\(([^)]*)\)\s*$", page)
    hint = paren.group(1) if paren else ""
    text = f"{hint} {snippet}"
    kind_match = KIND.search(hint) or KIND.search(snippet[:160])
    if not kind_match or not ENGLISH.search(text):
        return None
    kind = "film" if kind_match.group(1).lower() in ("film", "movie") else "TV series"
    title = clean_title(page)
    return Work(title, kind, page) if title and len(_words(title)) >= 1 else None


def theme_key(spec: CampaignSpec, themes: List[Dict[str, Any]]) -> str:
    for theme in themes:
        if theme.get("name") in WORK_SEARCHES:
            return theme["name"]
    return "default"


def discover_works(
    spec: CampaignSpec,
    themes: List[Dict[str, Any]],
    used: Optional[set] = None,
    fetch: Optional[Callable[[str], List[Dict[str, Any]]]] = None,
    limit: int = 12,
    views: Optional[Callable[[str], int]] = None,
) -> List[Work]:
    """Candidate films and TV series for the brief's theme, the best known first. Titles in `used` (lower case) are left out."""
    used = used or set()
    queries = WORK_SEARCHES[theme_key(spec, themes)]
    columns = [[as_work(r) for r in (fetch or fetch_wiki)(q)] for q in queries]
    works: List[Work] = []
    seen = set(used)
    for rank in range(max((len(c) for c in columns), default=0)):  # take one from each search in turn, so the mix is varied
        for column in columns:
            work = column[rank] if rank < len(column) else None
            if work and work.title.lower() not in seen:
                seen.add(work.title.lower())
                works.append(work)
    if works:
        with ThreadPoolExecutor(max_workers=4) as pool:
            for work, count in zip(works, pool.map(views or fetch_popularity, [w.page for w in works])):
                work.popularity = count
        works.sort(key=lambda w: -w.popularity)  # a well-known title is likelier to have a good compilation
    return works[:limit]


def _used_file(cache: Path, campaign_id: str) -> Path:
    return cache / f"used_titles_{campaign_id}.json"


def load_used(cache: Path, campaign_id: str) -> set:
    """Titles already used for this campaign (lower case), so each video comes from a different movie or series."""
    try:
        return {str(t).lower() for t in json.loads(_used_file(cache, campaign_id).read_text(encoding="utf-8"))}
    except (OSError, json.JSONDecodeError) as exc:
        log.debug("no used titles yet: %s", exc)
        return set()


def save_used(cache: Path, campaign_id: str, titles: set) -> None:
    path = _used_file(cache, campaign_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sorted(titles), indent=2), encoding="utf-8")


def story_queries(work: Work) -> List[str]:
    """YouTube searches for a compilation of one title's emotional scenes."""
    return [
        f"{work.title} {work.word} saddest scenes compilation",
        f"{work.title} {work.word} emotional scenes compilation",
        f"{work.title} {work.word} best emotional moments",
    ]
