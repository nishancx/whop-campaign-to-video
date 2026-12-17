"""Step 1: read a campaign page and its linked brief documents."""

from __future__ import annotations

import json
import logging
import re
import time
import urllib.error
import urllib.request
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import urlparse

log = logging.getLogger(__name__)

Fetcher = Callable[[str], str]

_PUSH = re.compile(r'self\.__next_f\.push\(\[1,("(?:[^"\\]|\\.)*")\]\)')
_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
DOC_HOSTS = {"docs.google.com"}
MAX_DOC_CHARS = 20000


class IngestError(Exception):
    """Raised when a campaign page cannot be read."""


def campaign_id_from_url(url: str) -> str:
    match = _UUID.search(url)
    if not match:
        raise IngestError(f"no campaign id (UUID) found in URL: {url}")
    return match.group(0)


COOKIE_HOSTS = ("contentrewards.com",)


def _host_allowed(url: str, hosts: Tuple[str, ...]) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return any(host == h or host.endswith("." + h) for h in hosts)


class _CookieSafeRedirects(urllib.request.HTTPRedirectHandler):
    """Follow redirects, but never carry the session cookie to a host that is not allowed."""

    def __init__(self, hosts: Tuple[str, ...]) -> None:
        super().__init__()
        self.hosts = hosts

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D102 (urllib hook)
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and not _host_allowed(newurl, self.hosts):
            for store in (new.headers, new.unredirected_hdrs):
                for name in [k for k in store if k.lower() == "cookie"]:
                    del store[name]
        return new


def fetch(
    url: str,
    cookie: Optional[str] = None,
    timeout: int = 30,
    cookie_hosts: Tuple[str, ...] = COOKIE_HOSTS,
) -> str:
    """Read a page. A session cookie is sent only to the allowed hosts and is never logged."""
    headers = {"User-Agent": "campaign-to-video/0.1"}
    if cookie:
        if _host_allowed(url, cookie_hosts):
            headers["Cookie"] = cookie
        else:
            log.warning("not sending the session cookie to %s", urlparse(url).hostname)
    req = urllib.request.Request(url, headers=headers)
    opener = urllib.request.build_opener(_CookieSafeRedirects(cookie_hosts))
    try:
        with opener.open(req, timeout=timeout) as resp:
            return resp.read().decode("utf-8", "replace")
    except (urllib.error.URLError, TimeoutError) as exc:
        raise IngestError(f"cannot fetch {url}: {exc}") from exc


def is_logged_in(html: str) -> Optional[bool]:
    """True when the page was served to a logged-in user. None when the page has no such signal."""
    for queries in _query_arrays(flight_text(html)):
        for query in queries:
            if query.get("queryKey") == ["user", "me"]:
                data = (query.get("state") or {}).get("data")
                return isinstance(data, dict) and bool(data)
    return None


def flight_text(html: str) -> str:
    """Join the Next.js flight chunks embedded in a page."""
    parts: List[str] = []
    for match in _PUSH.finditer(html):
        try:
            parts.append(json.loads(match.group(1)))
        except json.JSONDecodeError as exc:
            log.warning("skipping unreadable flight chunk: %s", exc)
    return "".join(parts)


_CHUNK = re.compile(r"(?:^|\n)([0-9a-f]+):T([0-9a-f]+),")
_REF = re.compile(r"^\$([0-9a-f]+)$")


def text_chunks(flight: str) -> Dict[str, str]:
    """Long strings are sent as separate rows `<id>:T<hex length>,<text>`. Map id to text.

    The length counts UTF-8 bytes, so cut by bytes, not characters.
    """
    chunks: Dict[str, str] = {}
    for match in _CHUNK.finditer(flight):
        size = int(match.group(2), 16)
        body = flight[match.end() : match.end() + size].encode("utf-8")[:size]
        chunks[match.group(1)] = body.decode("utf-8", "ignore")
    return chunks


def resolve_refs(obj: Any, chunks: Dict[str, str]) -> Any:
    """Replace "$9f"-style references with the text they point to. Unknown references stay as they are."""
    if isinstance(obj, str):
        match = _REF.match(obj)
        return chunks.get(match.group(1), obj) if match else obj
    if isinstance(obj, dict):
        return {k: resolve_refs(v, chunks) for k, v in obj.items()}
    if isinstance(obj, list):
        return [resolve_refs(v, chunks) for v in obj]
    return obj


def _balanced_end(text: str, start: int) -> int:
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        c = text[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c in "[{":
            depth += 1
        elif c in "]}":
            depth -= 1
            if depth == 0:
                return i + 1
    return -1


def _query_arrays(flight: str) -> List[List[Dict[str, Any]]]:
    """Every dehydrated `queries` array in the page. A page holds several, and the first can be a decoy."""
    arrays: List[List[Dict[str, Any]]] = []
    for match in re.finditer(re.escape('"queries":['), flight):
        start = match.start() + len('"queries":')
        end = _balanced_end(flight, start)
        if end < 0:
            continue
        try:
            parsed = json.loads(flight[start:end])
        except json.JSONDecodeError as exc:
            log.warning("skipping an unreadable query array: %s", exc)
            continue
        arrays.append([q for q in parsed if isinstance(q, dict)])
    return arrays


def find_campaign(html: str) -> Dict[str, Any]:
    """Return the campaign detail object from the page's dehydrated query cache."""
    flight = flight_text(html)
    arrays = _query_arrays(flight)
    if not arrays:
        raise IngestError("no query cache in page: it is not a campaign page, or the site changed")
    for queries in arrays:
        for query in queries:
            key = query.get("queryKey")
            if isinstance(key, list) and "detail" in json.dumps(key):
                data = (query.get("state") or {}).get("data")
                if isinstance(data, dict):
                    return resolve_refs(data, text_chunks(flight))
    if '"campaign-disclaimer"' in flight:
        raise IngestError(
            "campaign is gated behind a disclaimer; accept it in the browser, then save the page and use --html"
        )
    raise IngestError("campaign detail not found in the page data")


def _find_key(obj: Any, key: str) -> Any:
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for value in obj.values():
            found = _find_key(value, key)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for value in obj:
            found = _find_key(value, key)
            if found is not None:
                return found
    return None


def normalise_campaign(data: Dict[str, Any], url: str = "") -> Dict[str, Any]:
    """Reduce the page object to the fields later steps need."""
    cfg = data.get("configuration") or {}
    content = cfg.get("content") or {}
    refs = [
        r["url"]
        for r in (cfg.get("referenceMaterial") or [])
        if r.get("mediaType") == "external" and r.get("url")
    ]
    for link in ((cfg.get("rules") or {}).get("source") or {}).get("links") or []:
        if link not in refs:
            refs.append(link)
    payout_model = _find_key(cfg, "payoutModel") or []
    rates = [p for p in payout_model if isinstance(p, dict)]
    # Some campaigns list a rate of 0 for platforms that pay through country tiers.
    tier_rates = [
        t for t in ((cfg.get("geoRates") or {}).get("tiers") or []) if isinstance(t, dict)
    ]
    priced = [p for p in rates + tier_rates if (p.get("rate") or 0) > 0]
    first = max(priced, key=lambda p: p["rate"]) if priced else (rates[0] if rates else {})
    declared = int(((data.get("briefCounts") or {}).get("references")) or 0)
    locked = data.get("lockedReferences")
    hidden = max(locked if isinstance(locked, int) else 0, declared - len(refs), 0)
    return {
        "id": data.get("id", ""),
        "url": url,
        # Logged-out visitors do not get the brief's reference documents or full rules.
        "hidden_references": hidden,
        "restricted": hidden > 0,
        "name": data.get("name", ""),
        "description": data.get("description") or "",
        "guidelines": content.get("guidelines") or "",
        "content_types": [c.get("name", "") for c in content.get("contentTypes") or []],
        "categories": [c.get("name", "") for c in content.get("contentCategories") or []],
        "references": refs,
        "logo_required": bool(((cfg.get("rules") or {}).get("branding") or {}).get("logoRequired")),
        "caption_text": [
            str(t) for t in (((cfg.get("rules") or {}).get("caption") or {}).get("text") or []) if t
        ],
        "mentions": [
            str(m).lstrip("@")
            for m in (((cfg.get("rules") or {}).get("caption") or {}).get("mentions") or [])
        ],
        "payout": {
            "cpm": (first.get("rate") / 100.0) if first.get("rate") is not None else None,
            "min": (first.get("minPayout") / 100.0) if first.get("minPayout") is not None else None,
            "max": (first.get("maxPayout") / 100.0) if first.get("maxPayout") is not None else None,
            "platforms": [p.get("platform") for p in rates if p.get("platform")],
        },
        "docs": {},
    }


class _TextParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: List[str] = []
        self._skip = 0

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in ("script", "style"):
            self._skip += 1
        elif tag in ("p", "div", "br", "li", "h1", "h2", "h3", "tr"):
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style") and self._skip:
            self._skip -= 1

    def handle_data(self, data: str) -> None:
        if not self._skip:
            self.parts.append(data)


def html_to_text(html: str) -> str:
    parser = _TextParser()
    parser.feed(html)
    text = "".join(parser.parts)
    return re.sub(r"\n\s*\n+", "\n", text).strip()


def doc_text_url(url: str) -> Optional[str]:
    """Return a readable-text URL for a supported document link, else None."""
    parsed = urlparse(url)
    if parsed.netloc not in DOC_HOSTS:
        return None
    match = re.search(r"/document/d/([\w-]+)", parsed.path)
    if not match:
        return None
    return f"https://docs.google.com/document/d/{match.group(1)}/mobilebasic"


def _cached_raw(path: Path, ttl_hours: float, authenticated: bool) -> Optional[Dict[str, Any]]:
    """A recent cached campaign, if it is still good enough for this session."""
    if ttl_hours <= 0 or not path.is_file():
        return None
    try:
        cached = json.loads(path.read_text(encoding="utf-8"))
        age_hours = (time.time() - float(cached.get("fetched_at", 0))) / 3600
    except (OSError, json.JSONDecodeError, ValueError, TypeError) as exc:
        log.warning("ignoring unreadable cache %s: %s", path, exc)
        return None
    if age_hours > ttl_hours:
        return None
    if cached.get("restricted") and authenticated:
        return None  # the cache holds the logged-out view and we can now see more
    return cached


def ingest(
    url: str,
    cache_dir: Path,
    html: Optional[str] = None,
    fetcher: Optional[Fetcher] = None,
    cookie: Optional[str] = None,
    ttl_hours: float = 0.0,
) -> Dict[str, Any]:
    """Read the campaign page, then every supported linked document. Cache the result.

    `cookie` is the user's own session, sent to contentrewards.com only. With `ttl_hours` above zero,
    a cached copy younger than that is reused when `html` is not given.
    """
    fetcher = fetcher or fetch  # looked up now, so a replaced module-level fetch is honoured
    campaign_id = campaign_id_from_url(url)
    cache_file = cache_dir / campaign_id / "raw.json"
    if html is None:
        cached = _cached_raw(cache_file, ttl_hours, bool(cookie))
        if cached is not None:
            log.info("using cached campaign data (%s)", cache_file)
            return cached
    page = html if html is not None else (fetcher(url, cookie) if cookie else fetcher(url))
    raw = normalise_campaign(find_campaign(page), url)
    raw["id"] = raw["id"] or campaign_id
    raw["authenticated"] = is_logged_in(page) is True
    raw["fetched_at"] = time.time()
    for ref in raw["references"]:
        text_url = doc_text_url(ref)
        if not text_url:
            continue
        try:
            raw["docs"][ref] = html_to_text(fetcher(text_url))[:MAX_DOC_CHARS]
        except IngestError as exc:
            log.warning("skipping document %s: %s", ref, exc)
    target = cache_dir / raw["id"] / "raw.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(raw, indent=2, ensure_ascii=False), encoding="utf-8")
    return raw
