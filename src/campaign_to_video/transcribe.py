"""Transcribe footage with faster-whisper and cache the result as Whisper-style JSON.

The model must already be in the local cache. This step never downloads models.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from .models import Segment

log = logging.getLogger(__name__)

DEFAULT_MODEL = "small"
SAMPLE_BYTES = 4 * 1024 * 1024

# (media path, model name, language or None) -> (segments as dicts, detected language)
Runner = Callable[[Path, str, Optional[str]], Tuple[List[Dict[str, Any]], str]]


class TranscribeError(Exception):
    """Raised when transcription cannot run."""


def file_key(path: Path, model: str) -> str:
    """Cheap content key: size plus the first and last 4 MB, plus the model name."""
    try:
        size = path.stat().st_size
        digest = hashlib.sha256(f"{size}:{model}".encode("utf-8"))
        with path.open("rb") as handle:
            digest.update(handle.read(SAMPLE_BYTES))
            if size > 2 * SAMPLE_BYTES:
                handle.seek(-SAMPLE_BYTES, 2)
                digest.update(handle.read(SAMPLE_BYTES))
    except OSError as exc:
        raise TranscribeError(f"cannot read media file {path}: {exc}") from exc
    return digest.hexdigest()[:16]


def faster_whisper_runner(path: Path, model: str, language: Optional[str]) -> Tuple[List[Dict[str, Any]], str]:
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise TranscribeError(
            "faster-whisper is not installed. Install it yourself (pip install faster-whisper==1.2.1) "
            "or pass --transcript with a Whisper JSON file"
        ) from exc
    try:
        # local_files_only: fail instead of downloading a model without approval
        engine = WhisperModel(model, device="cpu", compute_type="int8", local_files_only=True)
    except Exception as exc:  # the library raises several exception types for a missing model
        raise TranscribeError(
            f"whisper model '{model}' is not in the local cache ({exc}). "
            "Download it yourself first, or choose another model with --whisper-model"
        ) from exc
    try:
        raw_segments, info = engine.transcribe(str(path), language=language, word_timestamps=True, vad_filter=True)
        segments = []
        for seg in raw_segments:
            segments.append(
                {
                    "start": float(seg.start),
                    "end": float(seg.end),
                    "text": seg.text.strip(),
                    "words": [
                        {"start": float(w.start), "end": float(w.end), "word": w.word.strip()}
                        for w in (seg.words or [])
                    ],
                }
            )
    except Exception as exc:  # decoding and model errors surface as many types
        raise TranscribeError(f"transcription failed for {path}: {exc}") from exc
    return segments, str(info.language)


def to_segments(items: List[Dict[str, Any]]) -> List[Segment]:
    out: List[Segment] = []
    for item in items:
        try:
            out.append(
                Segment(float(item["start"]), float(item["end"]), str(item["text"]).strip(), item.get("words") or [])
            )
        except (KeyError, TypeError, ValueError) as exc:
            log.warning("skipping bad transcript segment %r: %s", item, exc)
    return out


def transcribe(
    path: Path,
    cache_dir: Path,
    model: str = DEFAULT_MODEL,
    language: Optional[str] = None,
    runner: Runner = faster_whisper_runner,
) -> Tuple[List[Segment], str, Path]:
    """Return (segments, detected language, transcript JSON path). Reuses a cached transcript."""
    key = file_key(path, model)
    target = cache_dir / "transcripts" / f"{key}.json"
    if target.exists():
        try:
            data = json.loads(target.read_text(encoding="utf-8"))
            log.info("using cached transcript %s", target)
            return to_segments(data["segments"]), str(data.get("language", "")), target
        except (OSError, json.JSONDecodeError, KeyError) as exc:
            log.warning("ignoring unreadable cached transcript %s: %s", target, exc)
    items, detected = runner(path, model, language)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps({"language": detected, "model": model, "segments": items}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return to_segments(items), detected, target
