"""Cut short moments out of a long episode.

A clipping campaign often gives a whole episode. The strongest moments in talk and reality shows
(arguments, big reactions) are usually the loudest, so this takes the loudest stretches that do not
overlap, skipping the very start and end. It only measures sound, so a quiet but funny moment is missed.
"""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path
from typing import Callable, List, Optional

from . import energy

log = logging.getLogger(__name__)

MOMENT_SECONDS = 30.0
EDGE = 0.03  # share of the episode skipped at each end (opening titles, credits)


class EpisodeError(Exception):
    """Raised when an episode cannot be cut."""


def loudest_windows(loudness: List[float], count: int, length: float = MOMENT_SECONDS) -> List[float]:
    """Start times (seconds) of the `count` loudest stretches that do not overlap, in time order.
    `loudness` holds one level per second."""
    size = int(length)
    first, last = int(len(loudness) * EDGE), int(len(loudness) * (1 - EDGE)) - size
    if size < 1 or last < first:
        return []
    totals = sorted(((sum(loudness[s : s + size]) / size, s) for s in range(first, last + 1)), key=lambda t: (-t[0], t[1]))
    picked: List[int] = []
    for _level, start in totals:
        if len(picked) >= count:
            break
        if all(abs(start - other) >= size for other in picked):
            picked.append(start)
    return [float(s) for s in sorted(picked)]


def cut_moments(
    episode: Path,
    out_dir: Path,
    count: int,
    length: float = MOMENT_SECONDS,
    measure: Optional[Callable[[Path], List[float]]] = None,
) -> List[Path]:
    """Write up to `count` moments of the episode into `out_dir`. Moments already cut are kept."""
    try:
        loudness = (measure or energy.loudness_profile)(episode)
    except Exception as exc:  # the loudness reader raises ffmpeg and build errors
        raise EpisodeError(f"cannot measure the sound of {episode.name}: {exc}") from exc
    starts = loudest_windows(loudness, count, length)
    if not starts:
        raise EpisodeError(f"no moments found in {episode.name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    made = []
    for start in starts:
        out = out_dir / f"{episode.stem[:30]}-at{int(start) // 60:02d}m{int(start) % 60:02d}.mp4"
        if not out.is_file():
            part = out.with_suffix(".part.mp4")
            cmd = [
                "ffmpeg", "-y", "-loglevel", "error", "-ss", f"{start:.2f}", "-i", str(episode), "-t", f"{length:.2f}",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", str(part),
            ]
            try:
                subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=600)
            except (OSError, subprocess.SubprocessError) as exc:
                part.unlink(missing_ok=True)
                raise EpisodeError(f"could not cut {episode.name} at {start:.0f}s: {(getattr(exc, 'stderr', '') or exc)}"[:300]) from exc
            part.replace(out)
        made.append(out)
    return made
