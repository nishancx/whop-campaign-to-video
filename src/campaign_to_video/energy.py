"""Find the loudest stretch of a clip, for footage with no speech to guide the cut.

A music video opens quietly and builds. Starting at the loudest stretch gives the hook a strong first
three seconds. This is a plain loudness measure, not an understanding of the song.
"""

from __future__ import annotations

import logging
import re
import subprocess
from pathlib import Path
from typing import List

from .build import BuildError

log = logging.getLogger(__name__)

SILENCE_DB = -90.0
_RMS = re.compile(r"lavfi\.astats\.Overall\.RMS_level=(-?[\d.]+|-?inf|nan)", re.I)


def loudness_profile(path: Path) -> List[float]:
    """RMS level in dB for each second of audio. Silence counts as -90 dB."""
    af = (
        "aresample=16000,asetnsamples=n=16000:p=0,astats=metadata=1:reset=1,"
        "ametadata=print:key=lavfi.astats.Overall.RMS_level:file=-"
    )
    cmd = ["ffmpeg", "-hide_banner", "-nostats", "-loglevel", "error", "-i", str(path), "-vn", "-af", af, "-f", "null", "-"]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        stderr = getattr(exc, "stderr", "") or ""
        raise BuildError(f"cannot measure loudness of {path}: {exc} {stderr[:200]}") from exc
    return parse_profile(out)


def parse_profile(text: str) -> List[float]:
    values: List[float] = []
    for raw in _RMS.findall(text):
        try:
            value = float(raw)
        except ValueError:
            value = SILENCE_DB  # "-inf" or "nan" mean no sound
        values.append(max(value, SILENCE_DB) if value == value else SILENCE_DB)
    return values


def best_start(profile: List[float], length: float) -> float:
    """Start second of the loudest window. 0 when the clip is too short or silent throughout.

    Windows are compared by average power, so a few loud seconds count for more than a long
    stretch that is only slightly above the rest.
    """
    window = int(round(length))
    if window <= 0 or len(profile) <= window:
        return 0.0
    power = [10 ** (db / 10.0) for db in profile]
    best_i = 0
    total = sum(power[:window])
    best_total = total
    for i in range(1, len(profile) - window + 1):
        total += power[i + window - 1] - power[i - 1]
        if total > best_total * 1.0000001:  # strictly louder, so ties keep the earlier start
            best_total, best_i = total, i
    if max(profile) <= SILENCE_DB + 1:
        return 0.0
    return float(best_i)
