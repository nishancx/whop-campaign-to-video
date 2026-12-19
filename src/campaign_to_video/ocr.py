"""Find text burned into a video's picture (subtitles, captions, logos) without any extra install.

On a Mac this uses the Vision framework that ships with macOS, through a short Swift script run by the
`swift` tool that comes with Xcode. Where that is missing the check says it could not run, and the
checklist asks for a manual look. Nothing is sent anywhere.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

log = logging.getLogger(__name__)

SWIFT = r"""
import Foundation
import Vision
import AppKit

var results: [[String: Any]] = []
for path in CommandLine.arguments.dropFirst() {
    var boxes: [[String: Any]] = []
    if let image = NSImage(contentsOfFile: path),
       let cg = image.cgImage(forProposedRect: nil, context: nil, hints: nil) {
        let request = VNRecognizeTextRequest()
        request.recognitionLevel = .accurate
        request.usesLanguageCorrection = false
        let handler = VNImageRequestHandler(cgImage: cg, options: [:])
        try? handler.perform([request])
        for obs in (request.results ?? []) {
            if let top = obs.topCandidates(1).first {
                let b = obs.boundingBox
                boxes.append(["text": top.string, "x": b.origin.x, "y": b.origin.y, "w": b.size.width, "h": b.size.height, "conf": top.confidence])
            }
        }
    }
    results.append(["path": path, "boxes": boxes])
}
let data = try JSONSerialization.data(withJSONObject: results)
print(String(data: data, encoding: .utf8)!)
"""

SAMPLES = 10
SUBTITLE_ZONE = 0.36  # the bottom share of the picture where subtitles sit
MIN_WIDTH = 0.18  # a subtitle line spans at least this share of the picture width
MIN_CONFIDENCE = 0.5
FRAME_SHARE = 0.25  # subtitles if this share of sampled frames has a subtitle-like line
Reader = Callable[[List[Path]], List[List[Dict]]]


class OcrError(Exception):
    """Raised when text cannot be read."""


def available() -> bool:
    return sys.platform == "darwin" and shutil.which("swift") is not None


def _binary(cache: Path) -> Path:
    """The Swift reader, compiled once and kept in the cache (compiling takes about a minute; running takes seconds)."""
    folder = cache / "tools"
    binary = folder / "ocr-reader"
    source = folder / "ocr-reader.swift"
    if binary.is_file() and source.is_file() and source.read_text(encoding="utf-8") == SWIFT:
        return binary
    folder.mkdir(parents=True, exist_ok=True)
    source.write_text(SWIFT, encoding="utf-8")
    try:
        subprocess.run(["swiftc", "-O", str(source), "-o", str(binary)], capture_output=True, text=True, check=True, timeout=600)
    except (OSError, subprocess.SubprocessError) as exc:
        binary.unlink(missing_ok=True)
        raise OcrError(f"could not build the text reader: {exc} {(getattr(exc, 'stderr', '') or '')[-200:]}") from exc
    return binary


def read_text(images: List[Path], cache: Path = Path("cache")) -> List[List[Dict]]:
    """Text boxes found in each image. Coordinates are shares of the picture, with y counted from the bottom."""
    if not available() or shutil.which("swiftc") is None:
        raise OcrError("text reading needs macOS with the swift tools (Xcode command line tools)")
    binary = _binary(cache)
    try:
        out = subprocess.run([str(binary)] + [str(p) for p in images], capture_output=True, text=True, check=True, timeout=300).stdout
        data = json.loads(out)
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError) as exc:
        raise OcrError(f"could not read text: {exc} {(getattr(exc, 'stderr', '') or '')[-200:]}") from exc
    by_path = {d["path"]: d["boxes"] for d in data}
    return [by_path.get(str(p), []) for p in images]


def sample_frames(video: Path, folder: Path, count: int = SAMPLES, duration: Optional[float] = None) -> List[Path]:
    """Frames spread over the middle of the video (the first and last tenth hold titles and credits)."""
    if duration is None:
        try:
            duration = float(subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(video)],
                capture_output=True, text=True, check=True).stdout.strip())
        except (OSError, subprocess.CalledProcessError, ValueError) as exc:
            raise OcrError(f"cannot read the length of {video.name}: {exc}") from exc
    def grab(i: int) -> Optional[Path]:
        at = duration * (0.1 + 0.8 * (i + 0.5) / count)
        path = folder / f"f{i:02d}.png"
        try:  # seeking first means a stream only sends the bytes around each frame
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{at:.2f}", "-i", str(video), "-frames:v", "1", "-vf", "scale=1280:-2", str(path)], capture_output=True, timeout=60)
        except subprocess.TimeoutExpired:
            return None
        return path if path.is_file() else None

    with ThreadPoolExecutor(max_workers=6) as pool:
        return [p for p in pool.map(grab, range(count)) if p]


def subtitle_like(boxes: List[Dict]) -> bool:
    """True when a wide, confident line of text sits in the bottom zone, the way subtitles do."""
    for b in boxes:
        if b.get("conf", 0) < MIN_CONFIDENCE or len(str(b.get("text", "")).split()) < 2:
            continue
        top = b["y"] + b["h"]  # y runs from the bottom of the picture
        if top <= SUBTITLE_ZONE and b["w"] >= MIN_WIDTH:
            return True
    return False


def burned_subtitles(video: Path, reader: Optional[Reader] = None, frames: Optional[List[Path]] = None, cache: Path = Path("cache")) -> Tuple[Optional[bool], str]:
    """(True/False, detail). None when the check could not run."""
    try:
        with tempfile.TemporaryDirectory(prefix="campaign-sub-") as tmp:
            images = frames if frames is not None else sample_frames(video, Path(tmp))
            if not images:
                return None, "no frames could be read"
            found = [subtitle_like(b) for b in (reader or (lambda imgs: read_text(imgs, cache)))(images)]
    except OcrError as exc:
        return None, str(exc)
    share = sum(found) / len(found)
    return share >= FRAME_SHARE, f"subtitle-like text in {sum(found)} of {len(found)} sampled frames"


# ---------------------------------------------------------------- logos and watermarks
# A mark burned into a video is the same pixels in the same corner while the picture behind it changes.
# Text reading misses many logos, so this compares edges between frames of different shots instead.

MARK_SIZE = (640, 360)
MARK_FRAMES = 36
MARK_GROUP = 4  # neighbouring sampled frames compared together
MARK_CHANGE = 8.0  # the frames of a group must differ at least this much (mean grey), or it is one held shot
MARK_PIXELS = 200  # edge pixels that stay put in one corner
MARK_GROUPS = 3  # in at least this many groups


def mark_frames(video: Path, count: int = MARK_FRAMES, duration: Optional[float] = None) -> List["Image.Image"]:
    from PIL import Image

    with tempfile.TemporaryDirectory(prefix="campaign-mark-") as tmp:
        frames = sample_frames(video, Path(tmp), count, duration)
        out = []
        for path in frames:
            with Image.open(path) as img:
                out.append(img.convert("L").resize(MARK_SIZE))
    return out


def mark_scores(frames: List["Image.Image"]) -> Dict[str, List[int]]:
    """Per corner, the number of edge pixels that stayed put in each group of different shots, largest first."""
    from PIL import ImageChops, ImageFilter, ImageStat

    w, h = MARK_SIZE
    cw, ch = w // 4, int(h * 0.22)
    corners = {"top-left": (2, 2, cw, ch), "top-right": (w - cw, 2, w - 2, ch), "bottom-left": (2, h - ch, cw, h - 2), "bottom-right": (w - cw, h - ch, w - 2, h - 2)}
    edges = [f.filter(ImageFilter.FIND_EDGES).point(lambda v: 255 if v > 48 else 0) for f in frames]
    scores: Dict[str, List[int]] = {name: [] for name in corners}
    for i in range(0, len(frames) - MARK_GROUP + 1, 2):
        group = frames[i : i + MARK_GROUP]
        if min(ImageStat.Stat(ImageChops.difference(a, b)).mean[0] for a, b in zip(group, group[1:])) < MARK_CHANGE:
            continue
        for name, box in corners.items():
            kept = edges[i].crop(box)
            for other in edges[i + 1 : i + MARK_GROUP]:
                kept = ImageChops.darker(kept, other.crop(box).filter(ImageFilter.MaxFilter(3)))
            pixels, width = list(kept.getdata()), kept.width
            rows = [sum(1 for v in pixels[r * width : (r + 1) * width] if v) for r in range(kept.height)]
            scores[name].append(sum(n for n in rows if n < width * 0.6))  # a full-width line is a black-bar edge, not a mark
    return {name: sorted(values, reverse=True) for name, values in scores.items()}


def fixed_mark(video: Path, frames: Optional[List["Image.Image"]] = None) -> Tuple[Optional[bool], str]:
    """(True/False, detail): is there a logo or watermark in a corner? None when the check could not run."""
    try:
        images = frames if frames is not None else mark_frames(video)
    except (OcrError, OSError) as exc:
        return None, str(exc)
    if len(images) < MARK_GROUP:
        return None, "too few frames could be read"
    for name, values in mark_scores(images).items():
        if len(values) >= MARK_GROUPS and values[MARK_GROUPS - 1] >= MARK_PIXELS:
            return True, f"a mark stays in the {name} corner across different shots"
    return False, "no fixed mark in the corners"


# ---------------------------------------------------------------- checking before downloading


def check_samples(samples: List[Path], marks: bool = True, subtitles: bool = True, cache: Path = Path("cache")) -> Tuple[bool, Optional[str]]:
    """Look at a few short pieces of a video, taken before the whole file is downloaded.

    Returns (looked, why to refuse). `looked` is False when too few frames could be read to judge."""
    with tempfile.TemporaryDirectory(prefix="campaign-pieces-") as tmp:
        frames: List[Path] = []
        per_piece = max(MARK_FRAMES // max(len(samples), 1), MARK_GROUP)
        for i, piece in enumerate(samples):
            folder = Path(tmp) / str(i)
            folder.mkdir()
            try:
                frames += sample_frames(piece, folder, per_piece)
            except (OcrError, OSError) as exc:
                log.debug("cannot read a sample: %s", exc)
        if len(frames) < MARK_FRAMES // 2:
            return False, None
        if marks:
            from PIL import Image

            small = []
            for path in frames:
                with Image.open(path) as img:
                    small.append(img.convert("L").resize(MARK_SIZE))
            found, detail = fixed_mark(Path("samples"), small)
            if found:
                return True, f"it has a watermark: {detail}"
        if subtitles:
            found_subs, detail = burned_subtitles(Path("samples"), frames=frames[:: max(len(frames) // SAMPLES, 1)], cache=cache)
            if found_subs:
                return True, f"subtitles are burned into the picture ({detail})"
    return True, None
