"""Transcribe footage with faster-whisper and cache the result as Whisper-style JSON.

The model must already be in the local cache. This step never downloads models.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import os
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


def model_cached(model: str) -> bool:
    """True when faster-whisper is installed and the model is already on disk. Never downloads."""
    if importlib.util.find_spec("faster_whisper") is None:
        return False
    hub = os.environ.get("HUGGINGFACE_HUB_CACHE") or os.environ.get("HF_HUB_CACHE")
    root = Path(hub) if hub else Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface") / "hub"
    return (root / f"models--Systran--faster-whisper-{model}").is_dir()


def file_key(path: Path, model: str) -> str:
    """Cheap content key: size plus the first and last 4 MB, plus the model name."""
    try:
        size = path.stat().st_size
        digest = hashlib.sha256(f"v2:{size}:{model}".encode("utf-8"))  # v2: transcripts keep quality scores
        with path.open("rb") as handle:
            digest.update(handle.read(SAMPLE_BYTES))
            if size > 2 * SAMPLE_BYTES:
                handle.seek(-SAMPLE_BYTES, 2)
                digest.update(handle.read(SAMPLE_BYTES))
    except OSError as exc:
        raise TranscribeError(f"cannot read media file {path}: {exc}") from exc
    return digest.hexdigest()[:16]


def faster_whisper_runner(path: Path, model: str, language: Optional[str], vad: bool = True) -> Tuple[List[Dict[str, Any]], str]:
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
        raw_segments, info = engine.transcribe(str(path), language=language, word_timestamps=True, vad_filter=vad)
        segments = []
        for seg in raw_segments:
            segments.append(
                {
                    "start": float(seg.start),
                    "end": float(seg.end),
                    "text": seg.text.strip(),
                    "no_speech_prob": float(getattr(seg, "no_speech_prob", 0.0) or 0.0),
                    "avg_logprob": float(getattr(seg, "avg_logprob", 0.0) or 0.0),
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
                Segment(
                    float(item["start"]),
                    float(item["end"]),
                    str(item["text"]).strip(),
                    item.get("words") or [],
                    float(item.get("no_speech_prob") or 0.0),
                    float(item.get("avg_logprob") or 0.0),
                )
            )
        except (KeyError, TypeError, ValueError) as exc:
            log.warning("skipping bad transcript segment %r: %s", item, exc)
    return out


MAX_NO_SPEECH = 0.6
MIN_LOGPROB = -1.0
MIN_SPEECH_RATIO = 0.15
MIN_SPEECH_SECONDS = 3.0


def clean_speech(segments: List[Segment], duration: float) -> Tuple[List[Segment], str]:
    """Drop segments that are probably music or noise. Return (segments, reason).

    Whisper invents lyrics for music. A segment is dropped when Whisper doubts it is speech or is
    not confident. If what remains covers too little of the clip, there is no usable speech at all.
    """
    kept = [s for s in segments if s.no_speech_prob <= MAX_NO_SPEECH and s.avg_logprob >= MIN_LOGPROB]
    dropped = len(segments) - len(kept)
    spoken = sum(max(0.0, s.end - s.start) for s in kept)
    needed = max(MIN_SPEECH_SECONDS, MIN_SPEECH_RATIO * duration) if duration else MIN_SPEECH_SECONDS
    if not kept:
        return [], "no speech found" if not segments else f"all {dropped} segment(s) look like music or noise"
    if spoken < needed:
        return [], f"speech covers {spoken:.1f}s of {duration:.1f}s (needs {needed:.1f}s); treated as music"
    reason = f"dropped {dropped} low-confidence segment(s)" if dropped else ""
    return kept, reason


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
