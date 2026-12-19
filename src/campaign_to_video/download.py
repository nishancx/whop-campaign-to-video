"""Download the footage a brief provides. Nothing is fetched unless the caller opts in.

Rules this module keeps:
- Only links found in the campaign brief are used. HTTPS and a short host allow-list only.
- Downloads go to their own new folder, with a size cap, and are never executed.
- Each file is checked with ffprobe. Anything that is not a video is deleted.
- Archives are extracted by hand: video files only, flat names, size capped.
"""

from __future__ import annotations

import html as html_lib
import importlib.util
import ipaddress
import logging
import os
import re
import shutil
import socket
import subprocess
import sys
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, List, Optional, Tuple
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

from .build import BuildError, probe

log = logging.getLogger(__name__)

VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".webm", ".mkv"}
DEFAULT_MAX_BYTES = 1024 * 1024 * 1024  # 1 GiB per download
DEFAULT_FOLDER_FILES = 6  # most video files taken from one Drive folder
CHUNK = 1024 * 1024
ALLOWED_HOSTS = (
    "drive.google.com",
    "drive.usercontent.google.com",
    "www.dropbox.com",
    "dropbox.com",
    "dl.dropboxusercontent.com",
    "www.youtube.com",
    "youtube.com",
    "m.youtube.com",
    "youtu.be",
    "vimeo.com",  # handled by yt-dlp, like YouTube
    "www.vimeo.com",
    "player.vimeo.com",
    "dailymotion.com",
    "www.dailymotion.com",
    "dai.ly",
)

Opener = Callable[[urllib.request.Request], Any]


class DownloadError(Exception):
    """Raised when a download is refused or fails."""


@dataclass
class Candidate:
    url: str
    kind: str  # drive_file, drive_folder, dropbox_file, dropbox_folder, youtube, direct, unsupported
    supported: bool
    note: str = ""
    size: Optional[int] = None


def _project_ytdlp() -> Optional[Path]:
    """The yt-dlp in the project's own newer-Python environment, if it was set up."""
    path = Path(__file__).resolve().parents[2] / ".venv-ytdlp" / "bin" / "yt-dlp"
    return path if path.is_file() else None


LOGIN_ENV = "CAMPAIGN_YOUTUBE_LOGIN"  # set by --youtube-login; off unless you turn it on
LOGIN_BROWSERS = ("chrome", "firefox", "safari", "brave", "edge", "chromium")
BLOCKED = "not a bot"


def set_login(value: str) -> None:
    """Allow yt-dlp to use your YouTube login from a browser (such as "chrome" or "chrome:Profile 2")."""
    browser = value.split(":", 1)[0].lower()
    if browser not in LOGIN_BROWSERS:
        raise ValueError(f"unknown browser '{browser}'; use one of {', '.join(LOGIN_BROWSERS)}")
    os.environ[LOGIN_ENV] = value


def with_login(cmd: List[str], error: str) -> Optional[List[str]]:
    """The same command using your login, or None. The login is used ONLY after YouTube has refused the
    command without it, and only for yt-dlp. The cookies are read by yt-dlp and never written to a file."""
    value = os.environ.get(LOGIN_ENV, "")
    if not value or BLOCKED not in error or "--cookies-from-browser" in cmd:
        return None
    log.warning("YouTube refused without a login: trying again with your %s login", value.split(":", 1)[0])
    return cmd[:-1] + ["--cookies-from-browser", value, "--sleep-requests", "1", cmd[-1]]


def _ytdlp_command() -> Optional[List[str]]:
    """How to run yt-dlp. The project's own copy first (it can be newer than this Python allows), then a
    module of this Python, then a program on PATH. None when there is none."""
    own = _project_ytdlp()
    if own is not None:
        return [str(own)]
    if importlib.util.find_spec("yt_dlp") is not None:
        return [sys.executable, "-m", "yt_dlp"]
    exe = shutil.which("yt-dlp")
    return [exe] if exe else None


def _gdown_available() -> bool:
    return importlib.util.find_spec("gdown") is not None


def _is_youtube_video(parsed) -> bool:
    """A single video link. Channel, playlist and search links are refused: they could mean hundreds of files."""
    host = parsed.netloc.lower()
    if host == "youtu.be":
        return bool(parsed.path.strip("/"))
    if parsed.path.startswith("/shorts/") or parsed.path.startswith("/live/"):
        return True
    return parsed.path == "/watch" and bool(parse_qs(parsed.query).get("v"))


def is_public_host(host: str) -> bool:
    """True for an internet host. Refuses localhost, private networks and names that do not resolve."""
    host = (host or "").strip("[]").lower()
    if not host or host == "localhost" or host.endswith((".local", ".internal", ".lan", ".localhost")):
        return False
    try:
        addresses = [ipaddress.ip_address(host)]
    except ValueError:
        try:
            addresses = [ipaddress.ip_address(info[4][0]) for info in socket.getaddrinfo(host, 443, proto=socket.IPPROTO_TCP)]
        except (OSError, ValueError):
            return False
    return bool(addresses) and not any(
        a.is_private or a.is_loopback or a.is_link_local or a.is_reserved or a.is_multicast or a.is_unspecified for a in addresses
    )


# Pages whose own player streams the video with no file link. Only these are recorded.
PAGE_VIDEO = (("www.netflix.com", "/tudum/videos/"), ("netflix.com", "/tudum/videos/"))


def is_page_video(url: str) -> bool:
    parsed = urlparse(url)
    return any(parsed.netloc.lower() == host and parsed.path.startswith(prefix) and len(parsed.path) > len(prefix) for host, prefix in PAGE_VIDEO)


def classify(url: str, allow_any_host: bool = False) -> Candidate:
    """Decide how a link can be downloaded. `allow_any_host` lets a direct video file on any public host through
    (used for links found by web search); every other kind keeps the short host list."""
    parsed = urlparse(url)
    host = parsed.netloc.lower()
    path = parsed.path
    if parsed.scheme != "https":
        return Candidate(url, "unsupported", False, "only https links are downloaded")
    if host.endswith("drive.google.com"):
        if "/drive/folders/" in path or "/folders/" in path:
            if _gdown_available():
                return Candidate(url, "drive_folder", True, "lists the folder, then downloads its video files one by one")
            return Candidate(url, "drive_folder", False, "needs gdown to list a Drive folder; install it or download the files by hand")
        if _drive_id(url):
            return Candidate(url, "drive_file", True)
    if host in ("www.dropbox.com", "dropbox.com"):
        if path.startswith(("/scl/fo/", "/sh/")):
            return Candidate(url, "dropbox_folder", True, "downloads the folder as a zip; only video files are kept")
        if path.startswith(("/scl/fi/", "/s/")):
            return Candidate(url, "dropbox_file", True)
    if host in ("www.youtube.com", "youtube.com", "m.youtube.com", "youtu.be"):
        if not _is_youtube_video(parsed):
            return Candidate(url, "unsupported", False, "a YouTube channel or playlist link, not one video; pick a video by hand")
        if _ytdlp_command() is not None:
            return Candidate(url, "youtube", True, "downloaded with yt-dlp, up to 1080p")
        return Candidate(url, "youtube", False, "needs yt-dlp; install it or download the video by hand")
    if host in ("vimeo.com", "www.vimeo.com", "player.vimeo.com", "dailymotion.com", "www.dailymotion.com", "dai.ly"):
        video = bool(re.search(r"/(?:video/)?\d{5,}", path)) if "vimeo" in host else (path.startswith("/video/") or host == "dai.ly")
        if not video:
            return Candidate(url, "unsupported", False, "a channel or listing page, not one video; pick a video by hand")
        if _ytdlp_command() is not None:
            return Candidate(url, "ytdlp", True, "downloaded with yt-dlp, up to 1080p")
        return Candidate(url, "ytdlp", False, "needs yt-dlp; install it or download the video by hand")
    if is_page_video(url):
        from . import capture

        if capture.find_chrome():
            return Candidate(url, "page", True, "recorded from the page in a headless Chrome while it plays (real time)")
        return Candidate(url, "page", False, "needs Chrome to record this page's video; install it or save the video by hand")
    if Path(path).suffix.lower() in VIDEO_EXTS and (host in ALLOWED_HOSTS or (allow_any_host and is_public_host(host))):
        return Candidate(url, "direct", True)
    return Candidate(url, "unsupported", False, f"host or link type not supported: {host or url[:40]}")


def _drive_id(url: str) -> Optional[str]:
    match = re.search(r"/file/d/([\w-]+)", url)
    if match:
        return match.group(1)
    return (parse_qs(urlparse(url).query).get("id") or [None])[0]


def _with_dl(url: str) -> str:
    """Dropbox share links download when dl=1."""
    parsed = urlparse(url)
    query = parse_qs(parsed.query, keep_blank_values=True)
    query["dl"] = ["1"]
    return urlunparse(parsed._replace(query=urlencode(query, doseq=True)))


def request_url(cand: Candidate) -> str:
    if cand.kind == "drive_file":
        return "https://drive.usercontent.google.com/download?" + urlencode(
            {"id": _drive_id(cand.url) or "", "export": "download", "confirm": "t"}
        )
    if cand.kind in ("dropbox_file", "dropbox_folder"):
        return _with_dl(cand.url)
    return cand.url


def sanitise_name(name: str, fallback: str) -> str:
    base = Path(name.replace("\\", "/")).name
    base = re.sub(r"[^\w.\- ]", "_", base).strip(" .")
    return base[:120] or fallback


def _filename(headers: Any, url: str, fallback: str) -> str:
    disposition = headers.get("Content-Disposition", "") or ""
    match = re.search(r"filename\*=UTF-8''([^;]+)", disposition) or re.search(r'filename="?([^";]+)"?', disposition)
    if match:
        from urllib.parse import unquote

        return sanitise_name(unquote(match.group(1)), fallback)
    return sanitise_name(Path(urlparse(url).path).name, fallback)


def _unique(path: Path) -> Path:
    if not path.exists():
        return path
    for i in range(2, 1000):
        candidate = path.with_name(f"{path.stem}_{i}{path.suffix}")
        if not candidate.exists():
            return candidate
    raise DownloadError(f"too many files named {path.name}")


def _open(req: urllib.request.Request, opener: Optional[Opener]):
    try:
        return (opener or urllib.request.urlopen)(req)
    except (urllib.error.URLError, TimeoutError) as exc:
        raise DownloadError(f"request to {req.full_url[:80]} failed: {exc}") from exc


def head_size(cand: Candidate, opener: Optional[Opener] = None) -> Optional[int]:
    """Best-effort size in bytes. Returns None when the host does not say."""
    if not cand.supported or cand.kind in ("youtube", "ytdlp", "drive_file", "drive_folder", "dropbox_folder"):
        return None
    req = urllib.request.Request(request_url(cand), method="HEAD", headers={"User-Agent": "campaign-to-video/0.1"})
    try:
        with _open(req, opener) as resp:
            length = resp.headers.get("Content-Length")
            return int(length) if length and length.isdigit() else None
    except DownloadError as exc:
        log.warning("size lookup failed: %s", exc)
        return None


def _page_title(page: str) -> str:
    match = re.search(r"<title>(.*?)</title>", page, re.S | re.I)
    return html_lib.unescape(match.group(1)).strip()[:80] if match else ""


def _drive_confirm_url(page: str) -> Optional[str]:
    """Large Drive files first show a 'cannot scan for viruses' page whose form leads to the file."""
    form = re.search(r'<form[^>]*id="download-form"[^>]*action="([^"]+)"', page)
    if not form:
        return None
    action = html_lib.unescape(form.group(1))
    parsed = urlparse(action)
    if parsed.scheme != "https" or parsed.netloc.lower() not in ALLOWED_HOSTS:
        return None
    fields = {k: html_lib.unescape(v) for k, v in re.findall(r'<input type="hidden" name="([^"]+)" value="([^"]*)"', page)}
    return action + ("&" if "?" in action else "?") + urlencode(fields)


def _stream(
    cand: Candidate,
    dest_dir: Path,
    max_bytes: int,
    opener: Optional[Opener],
    confirm_url: Optional[str] = None,
) -> Path:
    req = urllib.request.Request(confirm_url or request_url(cand), headers={"User-Agent": "campaign-to-video/0.1"})
    with _open(req, opener) as resp:
        ctype = (resp.headers.get("Content-Type") or "").lower()
        if ctype.startswith("text/html"):
            page = resp.read(300_000).decode("utf-8", "replace")
            if cand.kind == "drive_file" and confirm_url is None:
                follow = _drive_confirm_url(page)
                if follow:
                    return _stream(cand, dest_dir, max_bytes, opener, confirm_url=follow)
            title = _page_title(page)
            raise DownloadError(
                "the host sent a web page, not the file" + (f' ("{title}")' if title else "") + ": a permission or download-limit page"
            )
        declared = resp.headers.get("Content-Length")
        if declared and declared.isdigit() and int(declared) > max_bytes:
            raise DownloadError(f"file is {int(declared) // (1024 * 1024)} MB, over the {max_bytes // (1024 * 1024)} MB cap")
        name = _filename(resp.headers, cand.url, "download.bin")
        target = _unique(dest_dir / name)
        written = 0
        try:
            with target.open("wb") as out:
                while True:
                    chunk = resp.read(CHUNK)
                    if not chunk:
                        break
                    written += len(chunk)
                    if written > max_bytes:
                        raise DownloadError(f"download exceeded the {max_bytes // (1024 * 1024)} MB cap")
                    out.write(chunk)
        except (DownloadError, OSError):
            target.unlink(missing_ok=True)
            raise
    return target


def _empty_archive_reason(seen: List[str]) -> str:
    """Say why a downloaded folder gave no video, so the user knows whether to look elsewhere."""
    if not seen:
        return "the folder downloaded but it is empty (the brand may have removed the footage, or the link is private)"
    kinds = ", ".join(sorted(set(seen))[:6])
    return f"the folder has {len(seen)} file(s) but no video files (found: {kinds})"


def _extract_videos(archive: Path, dest_dir: Path, max_bytes: int) -> List[Path]:
    """Extract only video files from a zip, flattening names. Everything else is ignored."""
    out: List[Path] = []
    seen: List[str] = []  # file types in the archive that were not videos
    total = 0
    try:
        with zipfile.ZipFile(archive) as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                if Path(info.filename).suffix.lower() not in VIDEO_EXTS:
                    seen.append(Path(info.filename).suffix.lower() or "(no extension)")
                    continue
                total += info.file_size
                if total > max_bytes:
                    raise DownloadError(f"archive videos exceed the {max_bytes // (1024 * 1024)} MB cap")
                target = _unique(dest_dir / sanitise_name(info.filename, "clip.mp4"))
                with zf.open(info) as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                out.append(target)
    except zipfile.BadZipFile as exc:
        raise DownloadError(f"{archive.name} is not a valid zip: {exc}") from exc
    finally:
        archive.unlink(missing_ok=True)
    if not out:
        raise DownloadError(_empty_archive_reason(seen))
    return out


def _youtube(cand: Candidate, dest_dir: Path, max_bytes: int) -> Path:
    base = _ytdlp_command()
    if not base:
        raise DownloadError("yt-dlp is not installed; install it or download the video by hand")
    template = str(dest_dir / "%(id)s.%(ext)s")
    cmd = base + [
        "--no-playlist", "--playlist-items", "1", "--max-downloads", "1",
        "--max-filesize", str(max_bytes), "--socket-timeout", "30", "--retries", "3", "--no-warnings", "--geo-bypass-country", "US",
        "-f", "bv*[height<=1080]+ba/b[height<=1080]/b", "--merge-output-format", "mp4",
        "--print", "after_move:filepath", "-o", template, cand.url,
    ]
    try:
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=900)
        except subprocess.CalledProcessError as exc:
            retry = with_login(cmd, str(exc.stderr))
            if retry is None:
                raise
            result = subprocess.run(retry, capture_output=True, text=True, check=True, timeout=900)
    except subprocess.CalledProcessError as exc:
        # --max-downloads ends with exit code 101 after a successful download
        if exc.returncode == 101 and exc.stdout.strip():
            result = exc
        else:
            raise DownloadError(f"yt-dlp failed for {cand.url}: {_short(exc.stderr)}") from exc
    except (OSError, subprocess.SubprocessError) as exc:
        raise DownloadError(f"yt-dlp failed for {cand.url}: {exc}") from exc
    lines = [ln for ln in (result.stdout or "").splitlines() if ln.strip()]
    if not lines:
        raise DownloadError(f"yt-dlp downloaded nothing for {cand.url}: the video may be too large (over the size cap) or private")
    return Path(lines[-1].strip())


def _short(text: Optional[str]) -> str:
    """The useful tail of a tool's error output."""
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    return " | ".join(lines[-2:])[:300] if lines else "no error text"


def list_drive_folder(url: str) -> List[Tuple[str, str]]:
    """(file id, file name) for every file in a public Drive folder. Lists only; nothing is downloaded."""
    try:
        import gdown
    except ImportError as exc:
        raise DownloadError("gdown is not installed; install it or download the folder by hand") from exc
    try:
        entries = gdown.download_folder(url=url, quiet=True, skip_download=True, remaining_ok=True, use_cookies=False)
    except Exception as exc:  # gdown raises plain exceptions for private folders and quota pages
        raise DownloadError(f"cannot list the Drive folder ({_short(str(exc))}); it may be private") from exc
    return [(e.id, Path(e.path).name) for e in (entries or [])]


def _drive_folder(cand: Candidate, dest_dir: Path, max_bytes: int, opener: Optional[Opener], max_files: int) -> List[Path]:
    """List a Drive folder, then download its video files one by one with the usual caps."""
    listed = list_drive_folder(cand.url)
    videos = [(fid, name) for fid, name in listed if Path(name).suffix.lower() in VIDEO_EXTS]
    if not videos:
        kinds = ", ".join(sorted({Path(n).suffix.lower() or "(no extension)" for _, n in listed})[:6])
        raise DownloadError(
            "the Drive folder is empty" if not listed else f"the Drive folder has {len(listed)} file(s) but no videos (found: {kinds})"
        )
    saved: List[Path] = []
    wanted = max(max_files, 1)
    failures: List[str] = []
    # Keep going past a failed file (a limit page, a too-large file) until enough are saved,
    # but never try more than three times as many files as wanted.
    for fid, name in sorted(videos, key=lambda item: item[1])[: wanted * 3]:
        if len(saved) >= wanted:
            break
        file_cand = Candidate(f"https://drive.google.com/file/d/{fid}/view", "drive_file", True)
        try:
            saved.append(_stream(file_cand, dest_dir, max_bytes, opener))
        except DownloadError as exc:
            log.warning("skipping %s: %s", name, exc)
            failures.append(str(exc))
    if not saved and failures:
        raise DownloadError(f"no file could be downloaded from the Drive folder; the last problem: {failures[-1]}")
    return saved


def _validated(paths: List[Path]) -> Tuple[List[Path], List[str]]:
    """Keep files ffprobe accepts as video and delete the rest. Returns (videos, names that were not videos)."""
    good: List[Path] = []
    rejected: List[str] = []
    for path in paths:
        try:
            probe(path)
            good.append(path)
        except BuildError as exc:
            log.warning("deleting %s, not a readable video: %s", path.name, _short(str(exc)))
            rejected.append(path.name)
            path.unlink(missing_ok=True)
    return good, rejected


def download(
    cand: Candidate,
    dest_dir: Path,
    max_bytes: int = DEFAULT_MAX_BYTES,
    opener: Optional[Opener] = None,
    max_files: int = DEFAULT_FOLDER_FILES,
) -> List[Path]:
    """Download one candidate. Returns the validated video files it produced."""
    if not cand.supported:
        raise DownloadError(f"not downloadable: {cand.note or cand.kind}")
    dest_dir.mkdir(parents=True, exist_ok=True)
    if cand.kind in ("youtube", "ytdlp"):
        files = [_youtube(cand, dest_dir, max_bytes)]
    elif cand.kind == "page":
        from . import capture

        try:
            files = capture.capture_page(cand.url, dest_dir, max_bytes=max_bytes, name=_slug_of(cand.url))
        except capture.CaptureError as exc:
            raise DownloadError(f"could not record {cand.url[:70]}: {exc}") from exc
    elif cand.kind == "drive_folder":
        files = _drive_folder(cand, dest_dir, max_bytes, opener, max_files)
    else:
        saved = _stream(cand, dest_dir, max_bytes, opener)
        if zipfile.is_zipfile(saved):
            files = _extract_videos(saved, dest_dir, max_bytes)
        else:
            files = [saved]
    videos, rejected = _validated(files)
    if not videos:
        if rejected:
            raise DownloadError(f"what was downloaded is not a video: {', '.join(rejected[:3])}")
        raise DownloadError(f"no readable video came from {cand.url[:80]}")
    return videos


def _slug_of(url: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", urlparse(url).path.strip("/").split("/")[-1].lower()).strip("-")[:60] or "page-video"


def plan_downloads(links: List[str], opener: Optional[Opener] = None) -> List[Candidate]:
    """Classify every link and look up sizes where the host allows it."""
    out = []
    for url in links:
        cand = classify(url)
        cand.size = head_size(cand, opener)
        out.append(cand)
    return out
