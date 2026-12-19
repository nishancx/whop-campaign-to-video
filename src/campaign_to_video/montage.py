"""A story montage cut from one long video.

A sound edit that tells a story needs several shots in order, not one scene. This module takes one long
video (a compilation of one show or character, in English), finds its shot changes, and picks one excerpt
from each equal part of the video in time order. The story of a compilation usually runs from light to
heavy, so time order gives a simple arc. The excerpts are joined into one silent clip that is as long as the
song stretch. The normal build then adds the lyrics and the hook on top.
"""

from __future__ import annotations

import logging
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Tuple

from .build import BuildError, probe

log = logging.getLogger(__name__)

SKIP_START = 0.06  # intros and title cards
SKIP_END = 0.06  # outros and end cards
SCENE_THRESHOLD = 0.35
MIN_SHOTS = 4
DARK = 6.0  # mean brightness (0-255) under which a frame counts as black


class MontageError(Exception):
    """Raised when a montage cannot be made."""


@dataclass
class Excerpt:
    start: float
    length: float
    src: Optional[Path] = None  # the file it comes from, when the story uses several


def scene_times(src: Path, runner: Optional[Callable[[List[str]], str]] = None) -> List[float]:
    """Times (seconds) where the picture cuts to a new shot. Reads a small copy of the video, so it is fast."""
    cmd = [
        "ffmpeg", "-hide_banner", "-nostats", "-i", str(src), "-an",
        "-vf", f"scale=320:-2,select='gt(scene,{SCENE_THRESHOLD})',showinfo", "-f", "null", "-",
    ]
    try:
        stderr = (runner or _stderr)(cmd)
    except (OSError, subprocess.SubprocessError) as exc:
        raise MontageError(f"could not find the shots in {src.name}: {exc}") from exc
    return sorted({round(float(m.group(1)), 2) for m in re.finditer(r"pts_time:([0-9.]+)", stderr)})


def _stderr(cmd: List[str]) -> str:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=900).stderr


def plan_excerpts(cuts: List[float], duration: float, count: int, length: float) -> List[Excerpt]:
    """One excerpt from each of `count` equal parts of the usable video, in time order.

    In each part the shot start nearest the middle is used, preferring a shot that lasts the whole excerpt.
    """
    if duration <= length * count or count < 1:
        raise MontageError(f"the video ({duration:.0f}s) is too short for {count} excerpts of {length:.1f}s")
    first, last = duration * SKIP_START, duration * (1 - SKIP_END)
    width = (last - first) / count
    ends = cuts[1:] + [duration]
    shots = list(zip(cuts, ends))
    picks: List[Excerpt] = []
    for i in range(count):
        lo, hi = first + i * width, first + (i + 1) * width
        mid = (lo + hi) / 2
        inside = [(s, e) for s, e in shots if lo <= s <= hi - length * 0.5 and s + length <= duration]
        if inside:
            inside.sort(key=lambda se: (se[1] - se[0] < length * 0.9, abs(se[0] - mid)))
            start = inside[0][0]
        else:
            start = min(max(mid - length / 2, 0.0), duration - length)
        picks.append(Excerpt(round(start, 2), round(length, 3)))
    return picks


def brightness(src: Path, at: float) -> float:
    """Mean brightness (0-255) of the frame at `at` seconds. 255 if it cannot be read, so it is kept."""
    from PIL import Image

    with tempfile.TemporaryDirectory(prefix="campaign-frame-") as tmp:
        frame = Path(tmp) / "f.png"
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{at:.2f}", "-i", str(src), "-frames:v", "1", "-vf", "scale=48:-2", str(frame)],
            capture_output=True,
        )
        try:
            with Image.open(frame) as img:
                pixels = list(img.convert("L").getdata())
        except OSError:
            return 255.0
    return sum(pixels) / max(len(pixels), 1)


def drop_dark(src: Path, picks: List[Excerpt], cuts: List[float], duration: float, measure: Callable[[Path, float], float] = brightness) -> List[Excerpt]:
    """Replace an excerpt that opens on a black frame with the next shot in its part, if there is one."""
    out: List[Excerpt] = []
    for pick in picks:
        if measure(src, pick.start + pick.length / 2) >= DARK:
            out.append(pick)
            continue
        later = [c for c in cuts if c > pick.start + pick.length and c + pick.length <= duration]
        replacement = next((Excerpt(c, pick.length) for c in later if measure(src, c + pick.length / 2) >= DARK), None)
        out.append(replacement or pick)
    return out


def stitch(src: Path, picks: List[Excerpt], out: Path, runner: Optional[Callable[[List[str]], None]] = None, audio: Optional[Path] = None, crf: int = 17) -> Path:
    """Join the excerpts into one clip. The sound is `audio` when given, else silence (an empty track, so players accept it)."""
    info = probe(src)
    width, height = int(info["width"]) // 2 * 2, int(info["height"]) // 2 * 2
    run = runner or _check
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="campaign-montage-") as tmp:
        parts = []
        for i, pick in enumerate(picks):
            part = Path(tmp) / f"part{i:02d}.mp4"
            run([
                "ffmpeg", "-y", "-loglevel", "error", "-ss", f"{pick.start:.3f}", "-i", str(pick.src or src), "-t", f"{pick.length:.3f}", "-an",
                "-vf", f"scale={width}:{height}:force_original_aspect_ratio=decrease,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=30",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p", str(part),
            ])
            parts.append(part)
        listing = Path(tmp) / "list.txt"
        listing.write_text("".join(f"file '{p}'\n" for p in parts), encoding="utf-8")
        total = sum(p.length for p in picks)
        run([
            "ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(listing),
            *(["-i", str(audio)] if audio else ["-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo"]), "-t", f"{total:.3f}",
            "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-movflags", "+faststart", str(out),
        ])
    return out


def _check(cmd: List[str]) -> None:
    try:
        subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=600)
    except (OSError, subprocess.SubprocessError) as exc:
        raise MontageError(f"ffmpeg failed: {exc} {(getattr(exc, 'stderr', '') or '')[-300:]}") from exc


def make_story_clip(src: Path, out: Path, total_length: float, shots: int = 8, cuts: Optional[List[float]] = None, audio: Optional[Path] = None, crf: int = 17) -> Tuple[Path, List[Excerpt]]:
    """Cut `shots` excerpts from the video, in time order, into one clip of `total_length` seconds."""
    try:
        duration = probe(src)["duration"]
    except BuildError as exc:
        raise MontageError(str(exc)) from exc
    cuts = scene_times(src) if cuts is None else cuts
    if len(cuts) < MIN_SHOTS:
        log.warning("only %d shot change(s) found in %s; excerpts are taken at even spacing", len(cuts), src.name)
        cuts = []
    length = total_length / shots
    picks = drop_dark(src, plan_excerpts(cuts, duration, shots, length), cuts, duration)
    return stitch(src, picks, out, audio=audio, crf=crf), picks


def shots_per_scene(scenes: int, shots: int) -> List[int]:
    """How many shots each scene gives: as equal as possible, the later scenes taking any extra."""
    base, extra = divmod(shots, scenes)
    return [base + (1 if i >= scenes - extra else 0) for i in range(scenes)]


def make_story_from_scenes(
    scenes: List[Path], out: Path, total_length: float, shots: int = 8, audio: Optional[Path] = None, crf: int = 17,
    cutter: Callable[[Path], List[float]] = scene_times,
) -> Tuple[Path, List[Excerpt]]:
    """Cut one story from several scene files, given in story order. Each scene gives its share of the shots."""
    if not scenes:
        raise MontageError("there are no scenes to cut from")
    scenes = scenes[:shots]
    length = total_length / shots
    picks: List[Excerpt] = []
    for path, count in zip(scenes, shots_per_scene(len(scenes), shots)):
        try:
            duration = probe(path)["duration"]
        except BuildError as exc:
            raise MontageError(str(exc)) from exc
        cuts = cutter(path)
        own = drop_dark(path, plan_excerpts(cuts, duration, count, length), cuts, duration)
        picks += [Excerpt(p.start, p.length, path) for p in own]
    return stitch(scenes[0], picks, out, audio=audio, crf=crf), picks
