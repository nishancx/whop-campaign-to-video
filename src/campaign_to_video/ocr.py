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
    frames = []
    for i in range(count):
        at = duration * (0.1 + 0.8 * (i + 0.5) / count)
        path = folder / f"f{i:02d}.png"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{at:.2f}", "-i", str(video), "-frames:v", "1", "-vf", "scale=1280:-2", str(path)], capture_output=True)
        if path.is_file():
            frames.append(path)
    return frames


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
