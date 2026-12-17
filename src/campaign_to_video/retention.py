"""Keep viewers watching: cut dead air and change the picture every few seconds.

Two edits, both free of any LLM:
- Dead-air cuts. Gaps in speech longer than a limit are removed, and silence before the first
  word is trimmed so the hook starts at once.
- Punch-in zooms. The picture alternates between normal and slightly zoomed on a 2-3 second
  rhythm, with a stronger punch about every 5-7 seconds as an attention reset.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from .models import CampaignSpec, Segment

Interval = Tuple[float, float]

PAD_BEFORE = 0.12  # seconds kept before a word
PAD_AFTER = 0.30  # seconds kept after a word
MAX_GAP = 0.70  # speech gaps longer than this are cut
LEAD_IN = 0.35  # silence kept before the first word
TAIL_OUT = 0.60  # silence kept after the last word
MIN_SAVING = 0.03  # ignore cuts that save less than this share of the clip
MAX_SEGMENT = 3.0  # no picture stays unchanged longer than this
CADENCE = (2.4, 2.0, 2.8)  # seconds between picture changes; the pattern repeats
LEVELS = (1.10, 1.16)  # zoom depth of each punch-in, in turn: the deeper one is the attention reset


@dataclass
class RetentionPlan:
    keeps: List[Interval] = field(default_factory=list)  # source seconds to keep, in order
    zooms: List[Tuple[float, float, float]] = field(default_factory=list)  # (start, end, zoom) in output seconds
    removed_seconds: float = 0.0
    notes: List[str] = field(default_factory=list)

    @property
    def out_duration(self) -> float:
        return sum(e - s for s, e in self.keeps)

    @property
    def max_unchanged(self) -> float:
        """Longest stretch of output with no zoom change."""
        return max((e - s for s, e, _ in self.zooms), default=0.0)

    def to_dict(self) -> dict:
        return {
            "cuts": [[round(s, 2), round(e, 2)] for s, e in self.keeps],
            "zoom_changes": len(self.zooms),
            "removed_seconds": round(self.removed_seconds, 2),
            "max_unchanged_seconds": round(self.max_unchanged, 2),
        }


def speech_spans(segments: List[Segment], start: float, end: float) -> List[Interval]:
    """Spoken spans inside [start, end]. Word timings are used when present."""
    spans: List[Interval] = []
    for seg in segments:
        if seg.end <= start or seg.start >= end:
            continue
        timed = []
        for word in seg.words:
            try:
                timed.append((float(word["start"]), float(word["end"])))
            except (KeyError, TypeError, ValueError):
                continue
        for ws, we in timed or [(seg.start, seg.end)]:
            if we > start and ws < end:
                spans.append((max(ws, start), min(we, end)))
    return sorted(spans)


def keep_intervals(
    segments: List[Segment],
    start: float,
    end: float,
    min_total: Optional[float] = None,
    max_gap: float = MAX_GAP,
) -> List[Interval]:
    """Source intervals to keep. Returns [(start, end)] unchanged when cuts are not worth making."""
    whole = [(start, end)]
    spans = speech_spans(segments, start, end)
    if not spans:
        return whole
    padded = [(max(start, s - PAD_BEFORE), min(end, e + PAD_AFTER)) for s, e in spans]
    merged: List[Interval] = [padded[0]]
    for s, e in padded[1:]:
        last_s, last_e = merged[-1]
        if s - last_e <= max_gap:
            merged[-1] = (last_s, max(last_e, e))
        else:
            merged.append((s, e))
    # open on the first word, close with a short breath after the last one
    merged[0] = (max(start, spans[0][0] - LEAD_IN), merged[0][1])
    merged[-1] = (merged[-1][0], min(end, spans[-1][1] + TAIL_OUT))
    total = sum(e - s for s, e in merged)
    if total >= (end - start) * (1 - MIN_SAVING):
        return whole
    if min_total is not None and total < min_total:
        return whole  # cutting would break the brief's minimum length
    return merged


def zoom_schedule(duration: float) -> List[Tuple[float, float, float]]:
    """(start, end, zoom) steps covering the output. Normal and zoomed shots alternate."""
    steps: List[Tuple[float, float, float]] = []
    t = 0.0
    i = 0
    punches = 0
    while t < duration - 0.05:
        length = min(CADENCE[i % len(CADENCE)], duration - t)
        if i % 2 == 0:
            zoom = 1.0
        else:
            zoom = LEVELS[punches % len(LEVELS)]
            punches += 1
        # fold a very short last step into the one before it, so no flash of a different shot
        if steps and length < 0.8:
            s0, _, z0 = steps[-1]
            steps[-1] = (s0, t + length, z0)
        else:
            steps.append((t, t + length, zoom))
        t += length
        i += 1
    return steps


def zoom_expression(zooms: List[Tuple[float, float, float]]) -> str:
    """An ffmpeg expression of time t that gives the zoom factor."""
    expr = "1"
    for start, end, zoom in reversed(zooms):
        if zoom > 1.0:
            expr = f"if(between(t,{start:.3f},{end:.3f}),{zoom:.3f},{expr})"
    return expr


def retention_enabled(spec: CampaignSpec, mode: str, footage_has_text: bool) -> Tuple[bool, str]:
    """Decide whether to apply retention edits. Returns (enabled, reason)."""
    if mode == "off":
        return False, "retention edits turned off"
    if mode == "on":
        return True, "retention edits turned on"
    if footage_has_text:
        return False, "footage is already edited with on-screen text; left as it is"
    return True, "retention edits on"


def plan_retention(
    spec: CampaignSpec,
    segments: List[Segment],
    start: float,
    end: float,
    mode: str = "auto",
    footage_has_text: bool = False,
) -> RetentionPlan:
    """Choose cuts and zooms for the window. Returns an empty plan when edits are off."""
    enabled, reason = retention_enabled(spec, mode, footage_has_text)
    if not enabled:
        return RetentionPlan(notes=[reason])
    keeps = keep_intervals(segments, start, end, spec.min_len)
    plan = RetentionPlan(keeps=keeps, removed_seconds=(end - start) - sum(e - s for s, e in keeps))
    if plan.removed_seconds > 0.05:
        plan.notes.append(f"cut {plan.removed_seconds:.1f}s of dead air in {len(keeps)} piece(s)")
    plan.zooms = zoom_schedule(plan.out_duration)
    plan.notes.append(f"picture changes about every {plan.max_unchanged:.1f}s or faster")
    return plan


def remap_time(t: float, keeps_relative: List[Interval]) -> Optional[float]:
    """Map a clip-relative time to output time after cuts. None when t falls inside a cut."""
    offset = 0.0
    for s, e in keeps_relative:
        if s <= t <= e:
            return offset + (t - s)
        offset += e - s
    return None
