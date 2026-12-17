"""Command line entry: `python -m campaign_to_video make-video <url> --footage <file>`."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import List, Optional

from . import extract, ingest, plan as planner, qa, transcribe
from .build import BuildError, build_video, probe
from .llm import claude_client, qwen_client
from .models import CampaignSpec, Segment
from .route import route

log = logging.getLogger("campaign_to_video")


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="campaign-to-video")
    sub = p.add_subparsers(dest="command", required=True)
    mv = sub.add_parser("make-video", help="campaign URL to a rule-checked video file")
    mv.add_argument("url")
    mv.add_argument("--footage", type=Path, help="local source video (download it from the brief links first)")
    mv.add_argument("--transcript", type=Path, help="Whisper-style JSON transcript of the footage")
    mv.add_argument("--transcribe", action="store_true", help="transcribe the footage with local faster-whisper")
    mv.add_argument("--whisper-model", default=transcribe.DEFAULT_MODEL, help="model name; must be cached locally")
    mv.add_argument("--html", type=Path, help="saved campaign page, for pages that need a login")
    mv.add_argument("--cache", type=Path, default=Path("cache"))
    mv.add_argument("--out", type=Path, default=Path("out"))
    mv.add_argument("--layout", choices=("crop", "blur"), default="crop")
    mv.add_argument("--llm", action="store_true", help="use Qwen to fill gaps and Claude to plan")
    mv.add_argument("--spec-only", action="store_true", help="stop after extraction and routing")
    return p


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def make_video(args: argparse.Namespace) -> int:
    html = args.html.read_text(encoding="utf-8") if args.html else None
    try:
        raw = ingest.ingest(args.url, args.cache, html=html)
    except ingest.IngestError as exc:
        log.error("ingest failed: %s", exc)
        return 2
    spec: CampaignSpec = extract.extract_heuristic(raw)
    if args.llm:
        client = qwen_client()
        if client:
            spec = extract.llm_fill(spec, raw, client)
        else:
            log.warning("--llm set but QWEN_BASE_URL and QWEN_MODEL are missing; skipping Qwen")
    out_dir = args.out / (spec.campaign_id or "campaign")
    _write(out_dir / "spec.json", json.dumps(spec.to_dict(), indent=2, ensure_ascii=False))

    result = route(spec)
    for warning in result.warnings:
        log.warning("%s", warning)
    if not result.ok or args.spec_only:
        for blocker in result.blockers:
            log.error("blocked: %s", blocker)
        print(f"archetype={result.archetype} spec={out_dir / 'spec.json'}")
        return 0 if args.spec_only else 3

    if not args.footage or not args.footage.exists():
        log.error("supply --footage. Brief footage links: %s", ", ".join(spec.footage_links) or "none found")
        return 4

    language = ""
    try:
        info = probe(args.footage)
        segments: List[Segment] = []
        if args.transcript:
            segments = planner.load_transcript(args.transcript)
        elif args.transcribe:
            segments, language, saved = transcribe.transcribe(args.footage, args.cache, args.whisper_model)
            log.info("transcript saved to %s (language %s, %d segments)", saved, language or "?", len(segments))
    except (BuildError, ValueError, transcribe.TranscribeError) as exc:
        log.error("%s", exc)
        return 4

    video_plan = planner.deterministic_plan(spec, result.archetype, segments, info["duration"])
    if args.llm:
        claude = claude_client()
        if claude:
            video_plan = planner.llm_plan(spec, result.archetype, segments, info["duration"], claude)
        else:
            log.warning("--llm set but ANTHROPIC_API_KEY is missing; using the deterministic plan")
    video_plan.layout = args.layout

    video_path = out_dir / "video.mp4"
    try:
        build_video(args.footage, video_path, video_plan.start, video_plan.end, video_plan.hook_text, segments, args.layout)
        final_info = probe(video_path)
    except BuildError as exc:
        log.error("%s", exc)
        return 5

    spoken = planner.window_text(segments, video_plan.start, video_plan.end)
    report = qa.summarise(qa.run_checks(spec, video_plan, final_info, spoken, language), spec)
    _write(out_dir / "plan.json", json.dumps(video_plan.to_dict(), indent=2, ensure_ascii=False))
    _write(out_dir / "caption.txt", video_plan.caption + "\n")
    _write(out_dir / "qa.json", json.dumps(report, indent=2))
    print(f"video={video_path} qa_passed={report['passed']}")
    return 0 if report["passed"] else 1


def main(argv: Optional[List[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _parser().parse_args(argv)
    if args.command == "make-video":
        return make_video(args)
    return 2


if __name__ == "__main__":
    sys.exit(main())
