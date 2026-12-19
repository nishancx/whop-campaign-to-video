"""Timed lyric lines for a sound edit.

The brief names a song (for example "Artist 'Song Title' Edits"). The song itself is added in the posting
app, so this module only needs it to learn WHEN each line is sung. It finds the song on YouTube with
yt-dlp, listens to it with faster-whisper (no VAD, because the voice is sung over music) and keeps the
stretch of the song that holds the title line, so the title hook is heard. The song file is analysed only,
and is never put in the video.

Lyrics from speech recognition can have spelling mistakes. The checklist says so. A lyrics file of your own
(`--lyrics-file`) replaces the listening step.
"""

from __future__ import annotations

import json
import logging
import math
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from . import download, transcribe
from .models import CampaignSpec, Segment

log = logging.getLogger(__name__)

DEFAULT_LENGTH = 27.0  # seconds of the song used for the video
LEAD_IN = 1.0  # start this long before the title line so the hook is heard early
MIN_VISIBLE = 0.6  # a line that shows for less than this is left out of the captions
TAIL = 0.35  # keep the song this long after the last line, so the end is not clipped
SONG_MAX_BYTES = 40 * 1024 * 1024
BAD_SONG_WORDS = (
    "slowed", "sped up", "speed up", "reverb", "nightcore", "remix", "cover", "karaoke", "instrumental", "8d", "edit", "tiktok", "mashup",
    "reaction", "tutorial", "lyric breakdown", "live",
)


class LyricsError(Exception):
    """Raised when lyrics cannot be found."""


@dataclass
class Lyrics:
    title: str
    artist: str
    segments: List[Segment]  # times start at 0 for the chosen stretch
    window_start: float = 0.0  # where the stretch starts in the song
    length: float = 0.0
    source: str = ""  # where the timing came from
    audio: Optional[Path] = None  # the whole song file, when it was found
    notes: List[str] = field(default_factory=list)

    @property
    def lines(self) -> List[str]:
        return [s.text for s in self.segments]

    def to_json(self) -> str:
        return json.dumps(
            {"language": "en", "segments": [{"start": s.start, "end": s.end, "text": s.text, "words": s.words} for s in self.segments]},
            indent=2, ensure_ascii=False,
        )


# ---------------------------------------------------------------- the song named by the brief


def song_from_spec(spec: CampaignSpec) -> Tuple[str, str]:
    """(title, artist) from a name like "Prinz 'Do They Let You Hear Me In Heaven' Edits". Empty strings if none."""
    match = re.search(r"""^\s*(?P<artist>[^'"“‘]*?)\s*['"“‘](?P<title>.{3,}?)['"”’](?:\s|$)""", spec.name or "")
    if not match:
        return "", ""
    artist = re.sub(r"\b(?:presents|official|new)\b", "", match.group("artist"), flags=re.I).strip(" -–:|")
    return match.group("title").strip(), artist


def _words(text: str) -> List[str]:
    return re.findall(r"[a-z0-9']+", (text or "").lower().replace("’", "'"))


def _title_overlap(title: str, text: str) -> float:
    want = set(_words(title))
    return len(want & set(_words(text))) / len(want) if want else 0.0


def rank_song_results(items: List[Dict[str, Any]], title: str, artist: str) -> List[Dict[str, Any]]:
    """Best match first. Slowed, sped up, remix and live versions are left out."""
    scored = []
    for item in items:
        text = f"{item.get('title') or ''} {item.get('channel') or item.get('uploader') or ''}".lower()
        if any(bad in text for bad in BAD_SONG_WORDS):
            continue
        duration = float(item.get("duration") or 0)
        if duration and not 60 <= duration <= 420:
            continue
        s = 4.0 * _title_overlap(title, text)
        if artist and set(_words(artist)) & set(_words(text)):
            s += 2.0
        if any(w in text for w in ("official audio", "official video", "lyric", "audio")):
            s += 1.0
        s += min(1.5, math.log10((item.get("view_count") or 0) + 1) / 5)
        if s >= 4.0:
            scored.append((s, item))
    return [item for _, item in sorted(scored, key=lambda p: -p[0])]


def find_song(
    title: str,
    artist: str,
    cache: Path,
    runner: Optional[Callable[[List[str]], str]] = None,
    max_bytes: int = SONG_MAX_BYTES,
) -> Optional[Path]:
    """Find the song on YouTube and save its audio in the cache. None if it cannot be found."""
    base = download._ytdlp_command()
    if not base:
        log.warning("yt-dlp is not installed, so the song cannot be found for its lyrics")
        return None
    run = runner or _run
    folder = cache / "songs"
    folder.mkdir(parents=True, exist_ok=True)
    cmd = base + [f"ytsearch6:{artist} {title} official audio".strip(), "--flat-playlist", "--dump-json", "--no-warnings", "--socket-timeout", "30", "--geo-bypass-country", "US"]
    items = []
    for line in run(cmd).splitlines():
        try:
            items.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    ranked = rank_song_results(items, title, artist)
    if not ranked:
        log.warning("no good match for the song %r by %r", title, artist)
        return None
    best = ranked[0]
    existing = next(iter(folder.glob(f"{best['id']}.*")), None)
    if existing:
        return existing
    out = run(
        base + [
            "--no-playlist", "--max-filesize", str(max_bytes), "--socket-timeout", "30", "--retries", "3", "--no-warnings", "--geo-bypass-country", "US",
            "-f", "bestaudio", "--print", "after_move:filepath", "-o", str(folder / "%(id)s.%(ext)s"), f"https://www.youtube.com/watch?v={best['id']}",
        ]
    )
    path = Path(out.strip().splitlines()[-1]) if out.strip() else None
    return path if path and path.is_file() else None


def _run(cmd: List[str]) -> str:
    try:
        try:
            return subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=300).stdout
        except subprocess.CalledProcessError as exc:
            retry = download.with_login(cmd, str(exc.stderr))
            if retry is None:
                raise
            return subprocess.run(retry, capture_output=True, text=True, check=True, timeout=300).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        raise LyricsError(f"{exc} {(getattr(exc, 'stderr', '') or '')[-200:]}") from exc


# ---------------------------------------------------------------- listening to it


def _sung(path: Path, model: str, language: Optional[str]) -> Tuple[List[Dict[str, Any]], str]:
    return transcribe.faster_whisper_runner(path, model, language, vad=False)


def listen(path: Path, cache: Path, model: str, runner: Optional[Callable] = None) -> List[Segment]:
    """Timed lines of the song. Whisper's doubt about 'speech' is ignored: it is singing."""
    try:
        segments, _language, _saved = transcribe.transcribe(path, cache, f"{model}", "en", runner or _sung)
    except transcribe.TranscribeError as exc:
        raise LyricsError(str(exc)) from exc
    return [s for s in segments if s.text.strip()]


def choose_window(
    segments: List[Segment],
    title: str,
    length: float = DEFAULT_LENGTH,
    song_end: Optional[float] = None,
    min_len: float = 0.0,
    max_len: Optional[float] = None,
) -> Tuple[float, float, bool]:
    """(start, length, heard) for the stretch of song to use.

    The stretch starts in the quiet gap before the title line and ends just after a line has finished,
    as close to `length` as the lines allow. It never ends in the middle of a sung line.
    `heard` says the title line was found.
    """
    if not segments:
        return 0.0, length, False
    end_of_song = song_end or max(s.end for s in segments) + 1.0
    ratios = [(_title_overlap(title, seg.text), seg) for seg in segments]
    top = max(r for r, _ in ratios)
    index = next((i for i, (r, _seg) in enumerate(ratios) if top >= 0.5 and r >= top - 0.15), None)  # the earliest line that matches well
    heard = index is not None
    i = index or 0
    anchor = segments[i]
    start = max(0.0, anchor.start - LEAD_IN)
    if i > 0 and segments[i - 1].end > start:
        # do not start inside the line before: start in the gap, or at the new line when there is no gap
        start = max(start, min(segments[i - 1].end + 0.05, anchor.start - 0.05))
    floor = max(min_len + 1.0, 6.0)
    ceiling = max_len - 0.5 if max_len else float("inf")
    options = []  # (end of the video, which is a line end plus a short tail)
    for n in range(i, len(segments)):
        gap = (segments[n + 1].start - segments[n].end) if n + 1 < len(segments) else TAIL
        end_here = segments[n].end + max(0.05, min(TAIL, gap - 0.05))  # never run into the next line
        if floor <= end_here - start <= ceiling and end_here <= end_of_song:
            options.append(end_here)
    if options:
        end = min(options, key=lambda e: abs(e - start - length))
    else:
        end = min(start + length, end_of_song)
    return round(start, 2), round(end - start, 2), heard


def song_clip(audio: Path, start: float, length: float, out: Path, fade: float = 0.4) -> Path:
    """The chosen stretch of the song as an audio file, with a short fade at the end."""
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error", "-ss", f"{start:.3f}", "-t", f"{length:.3f}", "-i", str(audio), "-vn",
        "-af", f"afade=t=out:st={max(length - fade, 0):.3f}:d={fade}", "-c:a", "aac", "-b:a", "192k", str(out),
    ]
    try:
        subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=120)
    except (OSError, subprocess.SubprocessError) as exc:
        raise LyricsError(f"could not cut the song: {exc} {(getattr(exc, 'stderr', '') or '')[-200:]}") from exc
    return out


def cut_stretch(segments: List[Segment], start: float, length: float) -> List[Segment]:
    """Lines inside [start, start+length], with times moved to start at 0."""
    end = start + length
    out: List[Segment] = []
    for seg in segments:
        if min(seg.end, end) - max(seg.start, start) < MIN_VISIBLE:
            continue  # only a sliver of this line is in the stretch
        words = []
        for w in seg.words or []:
            try:
                ws, we = float(w["start"]), float(w["end"])
            except (KeyError, TypeError, ValueError):
                continue
            if we > start and ws < end:
                words.append({"start": round(max(ws, start) - start, 3), "end": round(min(we, end) - start, 3), "word": str(w.get("word") or w.get("text") or "").strip()})
        out.append(Segment(round(max(seg.start, start) - start, 3), round(min(seg.end, end) - start, 3), seg.text.strip(), words))
    return out


# ---------------------------------------------------------------- lyrics you supply


def from_text(text: str, length: float = DEFAULT_LENGTH) -> List[Segment]:
    """Lines from a file. A line may start with a time ("0:04.5 words" or "4.5 words"). Lines with no time are spread evenly."""
    rows: List[Tuple[Optional[float], str]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = re.match(r"^\[?(?:(\d+):)?(\d+(?:\.\d+)?)\]?\s+(.*\S)$", line)
        if match:
            rows.append(((int(match.group(1) or 0) * 60) + float(match.group(2)), match.group(3)))
        else:
            rows.append((None, line))
    if not rows:
        return []
    if all(t is not None for t, _ in rows):
        times = [t for t, _ in rows]
        ends = times[1:] + [times[-1] + 3.0]
        return [Segment(t, min(e, t + 5.0), txt) for (t, txt), e in zip(rows, ends)]
    step = length / len(rows)
    return [Segment(round(i * step, 2), round((i + 1) * step - 0.1, 2), txt) for i, (_t, txt) in enumerate(rows)]


# ---------------------------------------------------------------- everything together


def get_lyrics(
    spec: CampaignSpec,
    cache: Path,
    model: str = "small",
    length: float = DEFAULT_LENGTH,
    lyrics_file: Optional[Path] = None,
    finder: Optional[Callable[..., Optional[Path]]] = None,
    listener: Optional[Callable[..., List[Segment]]] = None,
) -> Lyrics:
    """Timed lyric lines for the brief's song. Raises LyricsError when there are none."""
    title, artist = song_from_spec(spec)
    if lyrics_file is not None:
        try:
            text = Path(lyrics_file).read_text(encoding="utf-8")
        except OSError as exc:
            raise LyricsError(f"cannot read the lyrics file {lyrics_file}: {exc}") from exc
        segments = from_text(text, length)
        if not segments:
            raise LyricsError(f"the lyrics file {lyrics_file} has no lines")
        span = max(s.end for s in segments)
        return Lyrics(title, artist, segments, 0.0, max(min(length, span + 1.0), 6.0), "your lyrics file", ["lyrics came from your file"])
    if not title:
        raise LyricsError("the brief does not name a song, so there are no lyrics to time; pass --lyrics-file")
    audio = (finder or find_song)(title, artist, cache)
    if audio is None:
        raise LyricsError(f"could not find the song {title!r} to time its lyrics; pass --lyrics-file")
    heard = (listener or listen)(audio, cache, model)
    if not heard:
        raise LyricsError("the song was found but no words could be heard in it; pass --lyrics-file")
    start, span, found = choose_window(heard, title, length, min_len=spec.min_len or 0.0, max_len=spec.max_len)
    stretch = cut_stretch(heard, start, span)
    notes = [f"lyrics were heard in the song ({audio.name}) by speech recognition; check the spelling"]
    if not found:
        notes.append("the title line was not heard clearly; check that the title hook is in the video")
    return Lyrics(title, artist, stretch, start, span, f"the song audio ({audio.name})", audio, notes)
