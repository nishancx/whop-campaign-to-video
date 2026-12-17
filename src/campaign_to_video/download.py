"""Download the footage a brief provides. Nothing is fetched unless the caller opts in.

Rules this module keeps:
- Only links found in the campaign brief are used. HTTPS and a short host allow-list only.
- Downloads go to their own new folder, with a size cap, and are never executed.
- Each file is checked with ffprobe. Anything that is not a video is deleted.
- Archives are extracted by hand: video files only, flat names, size capped.
"""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, List, Optional
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

from .build import BuildError, probe

log = logging.getLogger(__name__)

VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".webm", ".mkv"}
DEFAULT_MAX_BYTES = 1024 * 1024 * 1024  # 1 GiB per download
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


def classify(url: str) -> Candidate:
    parsed = urlparse(url)
    host = parsed.netloc.lower()
    path = parsed.path
    if parsed.scheme != "https":
        return Candidate(url, "unsupported", False, "only https links are downloaded")
    if host.endswith("drive.google.com"):
        if "/drive/folders/" in path or "/folders/" in path:
            return Candidate(url, "drive_folder", False, "Drive folders cannot be listed without gdown; download the files by hand")
        if _drive_id(url):
            return Candidate(url, "drive_file", True)
    if host in ("www.dropbox.com", "dropbox.com"):
        if path.startswith(("/scl/fo/", "/sh/")):
            return Candidate(url, "dropbox_folder", True, "downloads the folder as a zip; only video files are kept")
        if path.startswith(("/scl/fi/", "/s/")):
            return Candidate(url, "dropbox_file", True)
    if host in ("www.youtube.com", "youtube.com", "m.youtube.com", "youtu.be"):
        if shutil.which("yt-dlp"):
            return Candidate(url, "youtube", True, "uses the yt-dlp found on PATH")
        return Candidate(url, "youtube", False, "needs yt-dlp on PATH; install it yourself or download by hand")
    if Path(path).suffix.lower() in VIDEO_EXTS and host in ALLOWED_HOSTS:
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
    if not cand.supported or cand.kind in ("youtube", "drive_file", "dropbox_folder"):
        return None
    req = urllib.request.Request(request_url(cand), method="HEAD", headers={"User-Agent": "campaign-to-video/0.1"})
    try:
        with _open(req, opener) as resp:
            length = resp.headers.get("Content-Length")
            return int(length) if length and length.isdigit() else None
    except DownloadError as exc:
        log.warning("size lookup failed: %s", exc)
        return None


def _stream(cand: Candidate, dest_dir: Path, max_bytes: int, opener: Optional[Opener]) -> Path:
    req = urllib.request.Request(request_url(cand), headers={"User-Agent": "campaign-to-video/0.1"})
    with _open(req, opener) as resp:
        ctype = (resp.headers.get("Content-Type") or "").lower()
        if ctype.startswith("text/html"):
            raise DownloadError("the host returned a web page, not a file (permission or quota page)")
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
    exe = shutil.which("yt-dlp")
    if not exe:
        raise DownloadError("yt-dlp is not on PATH; install it yourself or download the video by hand")
    template = str(dest_dir / "%(id)s.%(ext)s")
    cmd = [
        exe, "--no-playlist", "--max-filesize", str(max_bytes), "-f", "bv*[height<=1080]+ba/b",
        "--merge-output-format", "mp4", "--print", "after_move:filepath", "-o", template, cand.url,
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=900)
    except (OSError, subprocess.SubprocessError) as exc:
        stderr = getattr(exc, "stderr", "") or ""
        raise DownloadError(f"yt-dlp failed for {cand.url}: {exc} {stderr[-300:]}") from exc
    lines = [ln for ln in result.stdout.splitlines() if ln.strip()]
    if not lines:
        raise DownloadError(f"yt-dlp reported no file for {cand.url}")
    return Path(lines[-1].strip())


def _validated(paths: List[Path]) -> List[Path]:
    """Keep files ffprobe accepts as video. Delete the rest."""
    good: List[Path] = []
    for path in paths:
        try:
            probe(path)
            good.append(path)
        except BuildError as exc:
            log.warning("deleting %s, not a readable video: %s", path.name, exc)
            path.unlink(missing_ok=True)
    return good


def download(
    cand: Candidate,
    dest_dir: Path,
    max_bytes: int = DEFAULT_MAX_BYTES,
    opener: Optional[Opener] = None,
) -> List[Path]:
    """Download one candidate. Returns the validated video files it produced."""
    if not cand.supported:
        raise DownloadError(f"not downloadable: {cand.note or cand.kind}")
    dest_dir.mkdir(parents=True, exist_ok=True)
    if cand.kind == "youtube":
        files = [_youtube(cand, dest_dir, max_bytes)]
    else:
        saved = _stream(cand, dest_dir, max_bytes, opener)
        if zipfile.is_zipfile(saved):
            files = _extract_videos(saved, dest_dir, max_bytes)
        else:
            files = [saved]
    videos = _validated(files)
    if not videos:
        raise DownloadError(f"no readable video came from {cand.url[:80]}")
    return videos


def plan_downloads(links: List[str], opener: Optional[Opener] = None) -> List[Candidate]:
    """Classify every link and look up sizes where the host allows it."""
    out = []
    for url in links:
        cand = classify(url)
        cand.size = head_size(cand, opener)
        out.append(cand)
    return out
