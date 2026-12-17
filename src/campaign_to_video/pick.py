"""Choose which footage clips to turn into videos.

Rules, in order: skip files that cannot be used, prefer vertical clips close to a good length,
and rotate so the same clip is not used twice for a campaign until the others are used up.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Set

from .build import BuildError, has_audio, probe
from .download import VIDEO_EXTS
from .models import CampaignSpec

log = logging.getLogger(__name__)

TARGET_SECONDS = 25.0
MAX_SECONDS = 900.0  # transcribing a very long file is slow and rarely worth it
DEFAULT_MIN_SECONDS = 8.0


@dataclass
class Clip:
    path: Path
    duration: float
    width: int
    height: int
    audio: bool
    size: int

    @property
    def key(self) -> str:
        return f"{self.path.name}:{self.size}"

    @property
    def vertical(self) -> bool:
        return self.height > self.width


def scan_clips(folder: Path) -> List[Clip]:
    """Every readable video under the folder. Files that ffprobe rejects are skipped."""
    clips: List[Clip] = []
    if not folder.is_dir():
        return clips
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in VIDEO_EXTS or path.name.startswith("."):
            continue
        try:
            info = probe(path)
            audio = has_audio(path)
        except BuildError as exc:
            log.warning("skipping %s: %s", path.name, exc)
            continue
        clips.append(Clip(path, info["duration"], int(info["width"]), int(info["height"]), audio, path.stat().st_size))
    return clips


def usable(clip: Clip, spec: CampaignSpec) -> bool:
    low = spec.min_len or DEFAULT_MIN_SECONDS
    return low <= clip.duration <= MAX_SECONDS


def score(clip: Clip, spec: CampaignSpec) -> float:
    """Higher is better. A vertical clip near the target length, with sound, scores most."""
    high = spec.max_len or 60.0
    target = min(max(TARGET_SECONDS, spec.min_len or 0.0), high)
    value = 3.0 if clip.vertical else 0.0
    value -= abs(clip.duration - target) / target * 2.0
    if clip.audio:
        value += 1.0
    return value


def choose(clips: List[Clip], spec: CampaignSpec, count: int, used: Set[str]) -> List[Clip]:
    """Pick up to `count` clips. Unused ones first, best score first, then reuse if there are too few."""
    candidates = [c for c in clips if usable(c, spec)]
    ranked = sorted(candidates, key=lambda c: (-score(c, spec), c.path.name))
    fresh = [c for c in ranked if c.key not in used]
    chosen = fresh[:count]
    if len(chosen) < count:
        reused = [c for c in ranked if c.key in used][: count - len(chosen)]
        if reused:
            log.warning("only %d unused clip(s) left; reusing %d used clip(s)", len(chosen), len(reused))
        chosen += reused
    return chosen


def _used_file(cache_dir: Path, campaign_id: str) -> Path:
    return cache_dir / campaign_id / "used_clips.json"


def load_used(cache_dir: Path, campaign_id: str) -> Set[str]:
    path = _used_file(cache_dir, campaign_id)
    if not path.is_file():
        return set()
    try:
        return set(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError, TypeError) as exc:
        log.warning("ignoring unreadable %s: %s", path, exc)
        return set()


def save_used(cache_dir: Path, campaign_id: str, used: Set[str]) -> None:
    path = _used_file(cache_dir, campaign_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sorted(used), indent=2), encoding="utf-8")
