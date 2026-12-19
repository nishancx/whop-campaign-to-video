"""Step 6: cut, reframe to 9:16 and burn the hook and captions with ffmpeg.

This ffmpeg build has no text filters, so Pillow renders each caption state to a
transparent PNG. A concat list turns those PNGs into one overlay stream.
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont

from .models import Segment
from .retention import Interval, RetentionPlan, zoom_expression

log = logging.getLogger(__name__)

WIDTH, HEIGHT = 1080, 1920
HOOK_SECONDS = 3.0
FONT_CANDIDATES = (
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/Library/Fonts/Arial Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
)
WHITE = (255, 255, 255, 255)
YELLOW = (255, 221, 0, 255)
BLACK = (0, 0, 0, 255)


class BuildError(Exception):
    """Raised when ffmpeg or ffprobe fails."""


@dataclass
class Word:
    start: float
    end: float
    text: str
    line: int = 0  # the transcript line (sentence) the word belongs to


@dataclass
class Watermark:
    """A brand logo kept on screen for the whole clip."""

    path: Path
    position: str = "bottom-left"  # top-left | top-right | bottom-left | bottom-right
    scale: float = 0.14  # logo width as a share of the frame width
    opacity: float = 1.0


POSITIONS = ("top-left", "top-right", "bottom-left", "bottom-right")
# Margins keep the logo clear of phone status bars and the platform caption and button area.
MARGIN_SIDE = 48
MARGIN_TOP = 160
MARGIN_BOTTOM = 280


def watermark_xy(position: str) -> Tuple[str, str]:
    """ffmpeg overlay expressions for a corner position."""
    if position not in POSITIONS:
        raise BuildError(f"unknown watermark position '{position}'; use one of {', '.join(POSITIONS)}")
    vertical, horizontal = position.split("-")
    x = str(MARGIN_SIDE) if horizontal == "left" else f"W-w-{MARGIN_SIDE}"
    y = str(MARGIN_TOP) if vertical == "top" else f"H-h-{MARGIN_BOTTOM}"
    return x, y


@dataclass
class CaptionEvent:
    start: float
    end: float
    words: List[str]
    active: int


def probe(path: Path) -> Dict[str, float]:
    """Return width, height and duration of a video file."""
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height:format=duration", "-of", "json", str(path),
    ]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
        data = json.loads(out)
        stream = data["streams"][0]
        return {
            "width": int(stream["width"]),
            "height": int(stream["height"]),
            "duration": float(data["format"]["duration"]),
        }
    except (OSError, subprocess.CalledProcessError, json.JSONDecodeError, KeyError, IndexError, ValueError) as exc:
        stderr = getattr(exc, "stderr", "") or ""
        raise BuildError(f"ffprobe failed for {path}: {exc} {stderr[:200]}") from exc


def words_from_segments(segments: List[Segment], start: float, end: float) -> List[Word]:
    """Word timings inside [start, end], shifted so the clip starts at 0."""
    words: List[Word] = []
    for line, seg in enumerate(segments):
        if seg.end <= start or seg.start >= end:
            continue
        if seg.words:
            for w in seg.words:
                try:
                    ws, we, wt = float(w["start"]), float(w["end"]), str(w.get("word") or w.get("text")).strip()
                except (KeyError, TypeError, ValueError):
                    continue
                if wt and we > start and ws < end:
                    words.append(Word(max(ws, start) - start, min(we, end) - start, wt, line))
        else:
            tokens = seg.text.split()
            if not tokens:
                continue
            step = (seg.end - seg.start) / len(tokens)
            for i, tok in enumerate(tokens):
                ws, we = seg.start + i * step, seg.start + (i + 1) * step
                if we > start and ws < end:
                    words.append(Word(max(ws, start) - start, min(we, end) - start, tok, line))
    return words


def caption_events(words: List[Word], chunk: int = 3) -> List[CaptionEvent]:
    """Show up to `chunk` words at once with the spoken word highlighted.

    A group never holds words from two lines, so a caption never shows the end of one sentence with the
    start of the next. A long line is split into equal parts (7 words with chunk 3 gives 3, 2 and 2).
    """
    events: List[CaptionEvent] = []
    lines: List[List[Word]] = []
    for w in words:
        if lines and lines[-1][0].line == w.line:
            lines[-1].append(w)
        else:
            lines.append([w])
    for line in lines:
        parts = -(-len(line) // chunk)  # ceiling
        base_size, extra = divmod(len(line), parts)
        sizes = [base_size + 1] * extra + [base_size] * (parts - extra)  # the longer parts come first
        groups, at = [], 0
        for size in sizes:
            groups.append(line[at : at + size])
            at += size
        for group in groups:
            for i, w in enumerate(group):
                end = group[i + 1].start if i + 1 < len(group) else w.end
                events.append(CaptionEvent(w.start, max(end, w.start + 0.05), [g.text for g in group], i))
    return events


def timeline(
    duration: float, hook: str, events: List[CaptionEvent], hook_seconds: float = HOOK_SECONDS
) -> List[Tuple[float, float, bool, Optional[int]]]:
    """Split the clip into intervals: (start, end, hook shown, caption event index)."""
    cuts = {0.0, duration}
    if hook:
        cuts.add(min(hook_seconds, duration))
    for e in events:
        cuts.add(min(max(e.start, 0.0), duration))
        cuts.add(min(e.end, duration))
    ordered = sorted(cuts)
    out = []
    for a, b in zip(ordered, ordered[1:]):
        if b - a < 0.01:
            continue
        mid = (a + b) / 2
        idx = next((i for i, e in enumerate(events) if e.start <= mid < e.end), None)
        out.append((a, b, bool(hook) and mid < hook_seconds, idx))
    return out


def _font(size: int) -> ImageFont.FreeTypeFont:
    for path in FONT_CANDIDATES:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except OSError as exc:
                log.warning("cannot load font %s: %s", path, exc)
    return ImageFont.load_default(size)


def _wrap(draw: ImageDraw.ImageDraw, words: List[str], font, max_width: int) -> List[List[int]]:
    """Return lines as lists of word indexes."""
    lines: List[List[int]] = [[]]
    for i, word in enumerate(words):
        trial = " ".join(words[j] for j in lines[-1] + [i])
        if lines[-1] and draw.textlength(trial, font=font) > max_width:
            lines.append([i])
        else:
            lines[-1].append(i)
    return lines


Canvas = Tuple[int, int]  # width, height of the output picture


def _draw_text(
    img: Image.Image, words: List[str], active: Optional[int], size: int, center_y: int
) -> None:
    draw = ImageDraw.Draw(img)
    width = img.width
    font = _font(size)
    lines = _wrap(draw, words, font, int(width - (140 if width <= 1200 else width * 0.14)))
    line_h = int(size * 1.25)
    y = center_y - (len(lines) * line_h) // 2
    space = draw.textlength(" ", font=font)
    for line in lines:
        total = sum(draw.textlength(words[i], font=font) for i in line) + space * (len(line) - 1)
        x = (width - total) / 2
        for i in line:
            color = YELLOW if i == active else WHITE
            draw.text((x, y), words[i], font=font, fill=color, stroke_width=max(3, size // 14), stroke_fill=BLACK)
            x += draw.textlength(words[i], font=font) + space
        y += line_h


def render_frame(hook: Optional[str], caption: Optional[CaptionEvent], canvas: Canvas = (WIDTH, HEIGHT), cta: str = "") -> Image.Image:
    """The hook and caption on a transparent picture. A tall canvas has them high and low; a wide one keeps
    both inside the picture, with the caption near the bottom."""
    w, h = canvas
    img = Image.new("RGBA", canvas, (0, 0, 0, 0))
    if h >= w:
        hook_size, cap_size, hook_y, cap_y = 84, 76, 320, 1380
    else:
        hook_size, cap_size, hook_y, cap_y = round(h * 0.075), round(h * 0.068), round(h * 0.16), round(h * 0.84)
    if hook:
        _draw_text(img, hook.split(), None, hook_size, hook_y)
    if caption:
        _draw_text(img, caption.words, caption.active, cap_size, cap_y)
    if cta:
        _draw_text(img, cta.split(), None, round(cap_size * 0.6), 1620 if h >= w else round(h * 0.93))
    return img


def write_overlay(
    out_dir: Path, duration: float, hook: str, events: List[CaptionEvent], canvas: Canvas = (WIDTH, HEIGHT), cta: str = ""
) -> Path:
    """Write PNG frames and an ffconcat list. Returns the list path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cache: Dict[Tuple[bool, Optional[int]], str] = {}
    lines = ["ffconcat version 1.0"]
    last = ""
    for a, b, show_hook, idx in timeline(duration, hook, events):
        key = (show_hook, idx)
        if key not in cache:
            name = f"ov_{len(cache):04d}.png"
            render_frame(hook if show_hook else None, events[idx] if idx is not None else None, canvas, cta).save(out_dir / name)
            cache[key] = name
        last = cache[key]
        lines += [f"file '{last}'", f"duration {b - a:.3f}"]
    lines.append(f"file '{last}'")
    path = out_dir / "overlay.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


Crop = Tuple[int, int, int, int]  # width, height, x, y

MIN_CONTENT_FRACTION = 0.4  # ignore a crop that keeps less than this share of the frame
BAR_SYMMETRY = 8  # pixels; real letterbox bars are centred, dark scenes are not
NARROW_ASPECT = 0.62  # width/height up to this counts as vertical enough to fill the frame


def parse_cropdetect(stderr: str) -> Optional[Crop]:
    """The last crop box cropdetect printed. With reset=0 it only grows, so the last is the widest."""
    matches = re.findall(r"crop=(\d+):(\d+):(\d+):(\d+)", stderr)
    if not matches:
        return None
    w, h, x, y = (int(v) for v in matches[-1])
    return w, h, x, y


def detect_content_crop(
    src: Path, start: float, length: float, frame_w: int, frame_h: int, min_saving: float = 0.03
) -> Optional[Crop]:
    """Find black bars baked into the picture. Returns a crop box, or None when there is nothing to trim."""
    cmd = [
        "ffmpeg", "-hide_banner", "-ss", f"{start:.3f}", "-t", f"{min(length, 6.0):.3f}", "-i", str(src),
        "-vf", "cropdetect=limit=24:round=2:reset=0", "-an", "-f", "null", "-",
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        log.warning("cropdetect failed for %s, keeping the full frame: %s", src, exc)
        return None
    crop = parse_cropdetect(result.stderr)
    if not crop:
        return None
    w, h, x, y = crop
    if w <= 0 or h <= 0 or x < 0 or y < 0 or x + w > frame_w or y + h > frame_h:
        return None
    if w * h >= frame_w * frame_h * (1 - min_saving):
        return None  # no meaningful bars
    if w * h < frame_w * frame_h * MIN_CONTENT_FRACTION:
        return None  # probably a dark scene, not bars
    if abs(2 * x + w - frame_w) > BAR_SYMMETRY or abs(2 * y + h - frame_h) > BAR_SYMMETRY:
        return None  # bars are not centred: do not risk cutting real picture
    return crop


def choose_layout(layout: str, content_w: int, content_h: int) -> str:
    """'auto' fills the frame when the picture is already near 9:16. Any other shape keeps its own shape
    ('native'), with no blur. 'crop' and 'blur' are used only when asked for."""
    if layout != "auto":
        return layout
    return "crop" if content_h and content_w / content_h <= NARROW_ASPECT else "native"


MAX_NATIVE_WIDTH = 1920


def native_canvas(frame_w: int, frame_h: int, max_width: int = MAX_NATIVE_WIDTH) -> Canvas:
    """The picture size that keeps the source's shape: its own size, at most `max_width` wide, with even sides."""
    w = min(frame_w, max_width) // 2 * 2
    return w, max(2, round(w * frame_h / frame_w)) // 2 * 2


def has_audio(path: Path) -> bool:
    """True when the file has an audio stream."""
    cmd = ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(path)]
    try:
        return bool(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip())
    except (OSError, subprocess.CalledProcessError) as exc:
        raise BuildError(f"ffprobe failed for {path}: {exc}") from exc


def remap_words(words: List[Word], keeps: List[Interval]) -> List[Word]:
    """Move word times onto the cut timeline. Words that fall inside a cut are dropped."""
    out: List[Word] = []
    for w in words:
        offset = 0.0
        for ks, ke in keeps:
            if ks <= w.start <= ke:
                out.append(Word(offset + (w.start - ks), offset + (min(w.end, ke) - ks), w.text, w.line))
                break
            offset += ke - ks
    return out


def _select(keeps: List[Interval]) -> str:
    return "+".join(f"between(t,{s:.3f},{e:.3f})" for s, e in keeps)


def ffmpeg_cmd(
    src: Path,
    out: Path,
    start: float,
    end: float,
    layout: str = "crop",
    crop: Optional[Crop] = None,
    overlay: bool = True,
    watermark: Optional[Watermark] = None,
    keeps: Optional[List[Interval]] = None,
    zooms: Optional[List[Tuple[float, float, float]]] = None,
    has_audio_stream: bool = True,
    out_length: Optional[float] = None,
    canvas: Optional[Canvas] = None,
    crf: Optional[int] = None,
) -> List[str]:
    """Build the ffmpeg command. Run it with cwd set to the overlay directory.

    `keeps` are clip-relative intervals to keep (dead-air cuts). `zooms` are output-time zoom steps.
    `out_length` is the length after cuts; it defaults to the length of the source window.
    """
    window = end - start
    length = out_length if out_length is not None else window
    width, height = canvas or (WIDTH, HEIGHT)
    trim = f"fps=30,select='{_select(keeps)}',setpts=N/(30*TB)," if keeps else ""
    pre = f"crop={crop[0]}:{crop[1]}:{crop[2]}:{crop[3]}," if crop else ""
    if layout == "blur":
        base = (
            f"[0:v]{trim}{pre}split=2[a][b];[a]scale={width}:{height}:force_original_aspect_ratio=increase,"
            f"crop={width}:{height},boxblur=30:5[bg];[b]scale={width}:-2[fg];"
            "[bg][fg]overlay=(W-w)/2:(H-h)/2,setsar=1[base]"
        )
    elif layout == "native":
        base = f"[0:v]{trim}{pre}scale={width}:{height}:flags=lanczos,setsar=1[base]"
    else:
        base = (
            f"[0:v]{trim}{pre}scale={width}:{height}:force_original_aspect_ratio=increase,"
            f"crop={width}:{height},setsar=1[base]"
        )
    inputs = ["-ss", f"{start:.3f}", "-t", f"{window:.3f}", "-i", str(src)]
    parts = [base]
    stage = "base"
    next_input = 1
    if zooms and any(z > 1.0 for _, _, z in zooms):
        # Punch-in: scale up per frame, then crop back to the frame size from the centre.
        parts.append(
            f"[{stage}]scale=w='trunc({width}*({zoom_expression(zooms)})/2)*2':h=-2:eval=frame,"
            f"crop={width}:{height},setsar=1[zoomed]"
        )
        stage = "zoomed"
    if overlay:
        inputs += ["-f", "concat", "-safe", "0", "-i", "overlay.txt"]
        parts.append(f"[{next_input}:v]format=rgba,fps=30[ov];[{stage}][ov]overlay=0:0:eof_action=pass[comp]")
        stage = "comp"
        next_input += 1
    if watermark:
        # Last on top, so captions never cover it. The looped image lasts as long as the clip.
        x, y = watermark_xy(watermark.position)
        wm_width = max(16, int(width * watermark.scale))
        inputs += ["-loop", "1", "-framerate", "30", "-t", f"{length:.3f}", "-i", str(watermark.path)]
        parts.append(
            f"[{next_input}:v]scale={wm_width}:-1,format=rgba,colorchannelmixer=aa={watermark.opacity:.2f}[wm];"
            f"[{stage}][wm]overlay={x}:{y}:shortest=1[marked]"
        )
        stage = "marked"
    parts.append(f"[{stage}]format=yuv420p[v]")
    audio_map = "0:a?"
    if keeps and has_audio_stream:
        parts.append(f"[0:a]aselect='{_select(keeps)}',asetpts=N/SR/TB[a]")
        audio_map = "[a]"
    graph = ";".join(parts)
    return [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *inputs,
        "-filter_complex", graph, "-map", "[v]", "-map", audio_map,
        "-t", f"{length:.3f}", "-r", "30",
        "-c:v", "libx264", "-preset", "medium", "-crf", str(crf if crf is not None else 20),
        "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(out),
    ]


def build_video(
    src: Path,
    out: Path,
    start: float,
    end: float,
    hook: str,
    segments: List[Segment],
    layout: str = "auto",
    overlays: bool = True,
    watermark: Optional[Watermark] = None,
    retention: Optional[RetentionPlan] = None,
    canvas: Optional[Canvas] = None,
    crf: Optional[int] = None,
    cta: str = "",
) -> Dict[str, Any]:
    """Render the final MP4 exactly as the plan says. `layout`, `canvas` and `crf` come from the plan; this step
    makes no policy choices. (A layout of "auto" is still understood, for the plan step to resolve.)"""
    out = out.resolve()
    info = probe(src)
    frame_w, frame_h = int(info["width"]), int(info["height"])
    native = layout == "native"
    crop = None if native else detect_content_crop(src, start, end - start, frame_w, frame_h)
    content_w, content_h = (crop[0], crop[1]) if crop else (frame_w, frame_h)
    used = choose_layout(layout, content_w, content_h)
    if used == "native":
        crop = None
    out_canvas = canvas or (native_canvas(frame_w, frame_h) if used == "native" else (WIDTH, HEIGHT))

    window = end - start
    keeps_rel: Optional[List[Interval]] = None
    zooms = None
    out_len = window
    if retention and retention.keeps:
        rel = [(s - start, e - start) for s, e in retention.keeps]
        whole = len(rel) == 1 and abs(rel[0][0]) < 0.01 and abs(rel[0][1] - window) < 0.01
        keeps_rel = None if whole else rel
        out_len = retention.out_duration
        zooms = retention.zooms or None

    work = out.parent / "overlay"
    if overlays:
        words = words_from_segments(segments, start, end)
        if keeps_rel:
            words = remap_words(words, keeps_rel)
        work = write_overlay(work, out_len, hook, caption_events(words), out_canvas, cta).parent
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        work = out.parent
    if watermark:
        if not watermark.path.is_file():
            raise BuildError(f"watermark file not found: {watermark.path}")
        watermark = Watermark(watermark.path.resolve(), watermark.position, watermark.scale, watermark.opacity)
    cmd = ffmpeg_cmd(
        src.resolve(), out, start, end, used, crop, overlays, watermark,
        keeps_rel, zooms, has_audio(src) if keeps_rel else True, out_len, out_canvas, crf,
    )
    try:
        subprocess.run(cmd, cwd=str(work), capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        stderr = getattr(exc, "stderr", "") or ""
        raise BuildError(f"ffmpeg failed for {src} ({start}-{end}s): {exc} {stderr[:400]}") from exc
    return {
        "layout": used,
        "canvas": list(out_canvas),
        "crop": list(crop) if crop else None,
        "overlays": overlays,
        "watermark": (
            {"file": watermark.path.name, "position": watermark.position, "scale": watermark.scale, "opacity": watermark.opacity}
            if watermark
            else None
        ),
        "retention": retention.to_dict() if retention and (keeps_rel or zooms) else None,
        "duration": out_len,
    }
