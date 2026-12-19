"""Command line entry: `python -m campaign_to_video make-video <url> --footage <file>`."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import download, energy, extract, ingest, plan as planner, qa, reach, retention, sourcing, transcribe
from . import build, guidelines
from .build import BuildError, Watermark, build_video, probe
from .llm import build_client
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
    mv.add_argument("--guidelines", type=Path, help="house guidelines file (default: guidelines/default.json); the plan step reads it")
    mv.add_argument("--rules", type=Path, help=argparse.SUPPRESS)  # resolved rules from the one-command flow
    mv.add_argument("--story", type=Path, help=argparse.SUPPRESS)  # the story plan (one title, beats) from the one-command flow
    mv.add_argument("--caption-line", default="", help="the first line of the post caption, instead of one made from the brief")
    mv.add_argument("--cast", default="", help="who is in the clip, from the brief's cast list; puts the name first in the title and tags the handle")
    mv.add_argument("--title", default="", help="your own on-screen title")
    mv.add_argument("--cta-index", type=int, default=0, help=argparse.SUPPRESS)  # which call to action, rotated per clip
    mv.add_argument("--lyrics", action="store_true", help="the --transcript holds the song's lyrics: show them as captions and use the first line as the hook")
    mv.add_argument("--whisper-model", default=transcribe.DEFAULT_MODEL, help="model name; must be cached locally")
    mv.add_argument("--html", type=Path, help="a campaign page you saved from your browser")
    mv.add_argument("--cache", type=Path, default=Path("cache"))
    mv.add_argument("--out", type=Path, default=Path("out"))
    mv.add_argument("--layout", choices=("auto", "crop", "blur"), default="auto", help="auto picks by picture shape")
    mv.add_argument(
        "--overlays", choices=("auto", "on", "off"), default="auto",
        help="our hook and captions; auto turns them off when the footage already has text",
    )
    mv.add_argument("--reach", choices=("on", "off"), default="on", help="add reach hashtags and write a posting plan")
    mv.add_argument("--max-hashtags", type=int, default=reach.DEFAULT_MAX_HASHTAGS, help="hashtag budget for the caption")
    mv.add_argument("--regions", help="comma list of country codes such as US,UK,CA; default from the brief")
    mv.add_argument(
        "--retention", choices=("auto", "on", "off"), default="auto",
        help="cut dead air and add punch-in zooms; auto leaves footage that already has on-screen text alone",
    )
    mv.add_argument("--watermark", type=Path, help="brand logo image (PNG with transparency is best) kept on screen")
    mv.add_argument(
        "--watermark-position", choices=("auto",) + build.POSITIONS, default="auto",
        help="auto uses the corner from the brief, else bottom-left",
    )
    mv.add_argument("--watermark-scale", type=float, default=0.14, help="logo width as a share of the frame width")
    mv.add_argument("--watermark-opacity", type=float, default=1.0)
    mv.add_argument("--llm", action="store_true", help="use an LLM for gaps in the brief and for the plan")
    mv.add_argument(
        "--llm-provider", choices=("auto", "qwen", "claude"), default=None,
        help="auto (default, or LLM_PROVIDER) tries Qwen when its key is set, then Claude",
    )
    mv.add_argument("--flat-out", action="store_true", help=argparse.SUPPRESS)  # write straight into --out
    mv.add_argument("--spec-only", action="store_true", help="stop after extraction and routing")

    au = sub.add_parser("auto", help="one command: a saved campaign page in, finished video out")
    au.add_argument("source", help="the page you saved from your browser (or a campaign URL)")
    au.add_argument("--html", type=Path, help="saved page to use together with a campaign URL")
    au.add_argument("-n", "--count", type=int, default=1, help="how many videos to make, each from a different clip")
    au.add_argument("--footage-dir", type=Path, help="use the clips in this folder instead of downloading")
    au.add_argument("--no-download", action="store_true", help="never download; use clips already in the cache folder")
    au.add_argument("--find", action="store_true", help="search for more footage even when the brief supplies some")
    au.add_argument("--no-find", action="store_true", help="never search for footage when the brief supplies none")
    au.add_argument("--queries", help='search phrases separated by ";", instead of ones made from the brief')
    au.add_argument("--find-per-query", type=int, default=sourcing.DEFAULT_PER_QUERY, help="results taken per search phrase")
    au.add_argument("--max-mb", type=int, default=download.DEFAULT_MAX_BYTES // (1024 * 1024), help="size cap per download")
    au.add_argument("--guidelines", type=Path, help="house guidelines file (default: guidelines/default.json)")
    au.add_argument("--cast", default="", help="who is in the clips (from the brief's cast list)")
    au.add_argument("--title", default="", help="your own on-screen title")
    au.add_argument("--titles", help='movies or series to try for a story edit, as "Name|film;Name|TV series", instead of searching for titles')
    au.add_argument("--advisor", help="Ollama model that screens sources, checks frames and changes the title list during the run")
    au.add_argument("--status-file", type=Path, help="where the run writes what it is doing now")
    au.add_argument("--youtube-login", metavar="BROWSER", help="when YouTube blocks, retry with your login from this browser (such as chrome); off by default")
    au.add_argument("--director", choices=("off", "claude", "local"), default="off",
                    help="have a model look at every shot and cut a story edit from one relationship (campaign-agent turns this on)")
    au.add_argument("--montage", choices=("auto", "on", "off"), default="auto",
                    help="story montage for sound edits: several shots in order from one long video, with the song's lyrics. auto uses it for sound edits with no footage in the brief")
    au.add_argument("--shots", type=int, default=None, help="how many shots in a story montage (default: the guidelines)")
    au.add_argument("--song-seconds", type=float, default=27.0, help="length of the montage")
    au.add_argument("--silent", action="store_true", help="make the montage without the song's audio")
    au.add_argument("--lyrics-file", type=Path, help="your own lyrics, one line each (optionally '0:04 line'); replaces listening to the song")
    au.add_argument("--link-limit", type=int, default=3, help="most brief links to download")
    au.add_argument("--files-per-folder", type=int, default=download.DEFAULT_FOLDER_FILES, help="most videos taken from one Drive folder")
    au.add_argument("--cache", type=Path, default=Path("cache"))
    au.add_argument("--out", type=Path, default=Path("out"))
    au.add_argument("--refresh", action="store_true", help="ignore the cached campaign data")
    au.add_argument("--partial", action="store_true", help="go on even when the brief's documents are hidden")
    au.add_argument("--no-llm", action="store_true", help="skip the LLM even when an API key is set")
    au.add_argument("--llm-provider", choices=("auto", "qwen", "claude"), default=None)
    au.add_argument("--no-transcribe", action="store_true", help="skip speech transcription")
    au.add_argument("--whisper-model", default=transcribe.DEFAULT_MODEL)
    au.add_argument("--layout", choices=("auto", "crop", "blur"), default="auto")
    au.add_argument("--overlays", choices=("auto", "on", "off"), default="auto")
    au.add_argument("--retention", choices=("auto", "on", "off"), default="auto")
    au.add_argument("--watermark", type=Path, help="brand logo to keep on screen")
    au.add_argument("--watermark-position", choices=("auto",) + build.POSITIONS, default="auto")
    au.add_argument("--watermark-scale", type=float, default=0.14)
    au.add_argument("--watermark-opacity", type=float, default=1.0)
    au.add_argument("--regions", help="country codes such as US,UK,CA")
    au.add_argument("--max-hashtags", type=int, default=None)
    au.add_argument("--open", action="store_true", help="show the first video in Finder when done")

    fp = sub.add_parser("footage", help="list the footage a brief provides; download it only with --yes")
    fp.add_argument("url")
    fp.add_argument("--html", type=Path, help="a campaign page you saved from your browser")
    fp.add_argument("--cache", type=Path, default=Path("cache"))
    fp.add_argument("--yes", action="store_true", help="download the supported links (default is a dry run)")
    fp.add_argument("--max-mb", type=int, default=download.DEFAULT_MAX_BYTES // (1024 * 1024), help="size cap per download")
    fp.add_argument("--limit", type=int, default=3, help="most links to download in one run")
    fp.add_argument("--files-per-folder", type=int, default=download.DEFAULT_FOLDER_FILES, help="most videos taken from one Drive folder")
    return p


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _fmt_size(size: Optional[int]) -> str:
    return "size unknown" if size is None else f"{size / (1024 * 1024):.1f} MB"


def footage(args: argparse.Namespace) -> int:
    """Show where the brief's footage lives. Download only when --yes is given."""
    html = args.html.read_text(encoding="utf-8") if args.html else None
    try:
        raw = ingest.ingest(args.url, args.cache, html=html)
    except ingest.IngestError as exc:
        log.error("ingest failed: %s", exc)
        return 2
    spec = extract.extract_heuristic(raw)
    if not spec.footage_links:
        log.error("the brief has no footage links; supply your own file with make-video --footage")
        return 4
    candidates = download.plan_downloads(spec.footage_links)
    for i, c in enumerate(candidates, 1):
        status = "ok " if c.supported else "no "
        print(f"{i:>2}. [{status}] {c.kind:<14} {_fmt_size(c.size):<13} {c.url[:90]}")
        if c.note:
            print(f"      {c.note}")
    if spec.official_footage_only:
        print("The brief allows approved footage only. Use these links, not other sources.")
    todo = [c for c in candidates if c.supported][: max(args.limit, 0)]
    if not args.yes:
        print(f"Dry run: nothing downloaded. {len(todo)} link(s) would be fetched with --yes.")
        return 0
    dest = args.cache / "footage" / (spec.campaign_id or "campaign")
    saved: List[Path] = []
    for cand in todo:
        try:
            saved += download.download(cand, dest, args.max_mb * 1024 * 1024, max_files=args.files_per_folder)
        except download.DownloadError as exc:
            log.error("%s", exc)
    for path in saved:
        print(f"saved {path} ({_fmt_size(path.stat().st_size)})")
    return 0 if saved else 6


def find_watermark(name: str, dirs: List[Path]) -> Optional[Path]:
    """Look for the asset the brief names, in the places a clipper usually keeps brand files."""
    if not name:
        return None
    for folder in dirs:
        if folder.is_dir():
            for path in folder.rglob(name):
                if path.is_file():
                    return path
    return None


def make_watermark(args: argparse.Namespace, spec: CampaignSpec) -> Optional[Watermark]:
    """Choose the watermark file and placement. Raises ValueError for unusable settings."""
    path = args.watermark
    if path is None:
        path = find_watermark(spec.watermark_file, [args.cache / "footage" / spec.campaign_id, Path("assets")])
        if path:
            log.info("using watermark %s found for the brief's %s", path, spec.watermark_file)
    if path is None:
        if spec.watermark_required:
            log.warning(
                "the brief requires a visible watermark/logo (%s). Download it from the brand assets and pass --watermark",
                spec.watermark_file or "no file name given",
            )
        return None
    if not 0.03 <= args.watermark_scale <= 0.5:
        raise ValueError("--watermark-scale must be between 0.03 and 0.5")
    if not 0.1 <= args.watermark_opacity <= 1.0:
        raise ValueError("--watermark-opacity must be between 0.1 and 1.0")
    try:
        from PIL import Image

        with Image.open(path) as img:
            img.verify()
    except Exception as exc:  # Pillow raises several types for unreadable images
        raise ValueError(f"cannot read watermark image {path}: {exc}") from exc
    position = args.watermark_position
    if position == "auto":
        position = spec.watermark_position or "bottom-left"
    return Watermark(path, position, args.watermark_scale, args.watermark_opacity)


def make_video(args: argparse.Namespace, preloaded: Optional[Tuple[Dict[str, Any], CampaignSpec]] = None) -> int:
    """Run the whole build for one clip. `preloaded` is (raw brief, spec) when the caller already read the brief."""
    if preloaded is None:
        html = args.html.read_text(encoding="utf-8") if args.html else None
        try:
            raw = ingest.ingest(args.url, args.cache, html=html)
        except ingest.IngestError as exc:
            log.error("ingest failed: %s", exc)
            return 2
        spec: CampaignSpec = extract.extract_heuristic(raw)
    else:
        raw, spec = preloaded
    llm = None
    if args.llm:
        try:
            llm = build_client(args.llm_provider)
        except ValueError as exc:
            log.error("%s", exc)
            return 2
        if llm is None:
            log.warning(
                "--llm set but no API key found. Set QWEN_API_KEY (or DASHSCOPE_API_KEY) for Qwen, "
                "or ANTHROPIC_API_KEY for Claude. Using the rule-based steps only"
            )
        else:
            log.info("LLM: %s", llm.describe())
            if preloaded is None:
                spec = extract.llm_fill(spec, raw, llm)
                if llm.last_provider:
                    log.info("brief gaps filled by %s", llm.last_provider)
    out_dir = args.out if getattr(args, "flat_out", False) else args.out / (spec.campaign_id or "campaign")
    _write(out_dir / "spec.json", json.dumps(spec.to_dict(), indent=2, ensure_ascii=False))

    result = route(spec)
    for warning in result.warnings:
        if preloaded is not None:
            break  # the caller already showed these once
        if args.footage and "--footage" in warning:
            continue  # the footage was supplied
        log.warning("%s", warning)
    if not result.ok or args.spec_only:
        for blocker in result.blockers:
            log.error("blocked: %s", blocker)
        print(f"archetype={result.archetype} spec={out_dir / 'spec.json'}")
        return 0 if args.spec_only else 3

    if not args.footage or not args.footage.exists():
        log.error(
            "supply --footage. Run `footage <url>` to list or download the brief's footage. Links: %s",
            ", ".join(spec.footage_links) or "none found",
        )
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
            segments, reason = transcribe.clean_speech(segments, info["duration"])
            if reason:
                log.info("speech filter: %s", reason)
            if not segments:
                language = ""  # language detection on music is unreliable
    except (BuildError, ValueError, transcribe.TranscribeError) as exc:
        log.error("%s", exc)
        return 4

    reach_plan = None
    extras: List[str] = []
    if args.reach == "on":
        regions = [r.strip() for r in args.regions.split(",") if r.strip()] if args.regions else None
        reach_plan = reach.build_reach_plan(
            spec, planner.subject_from_spec(spec), regions=regions, max_hashtags=args.max_hashtags
        )
        extras = reach_plan["hashtags"]["extra"]
    loudness: Optional[List[float]] = None
    if not segments and info["duration"] > 40:
        try:
            loudness = energy.loudness_profile(args.footage) if build.has_audio(args.footage) else None
        except BuildError as exc:
            log.warning("loudness not measured, starting the clip at the beginning: %s", exc)
    video_plan = planner.deterministic_plan(
        spec, result.archetype, segments, info["duration"], args.footage, args.overlays, extras, loudness
    )
    if llm is not None:
        video_plan = planner.llm_plan(
            spec, result.archetype, segments, info["duration"], llm, args.footage, args.overlays, extras
        )
        if video_plan.source == "llm":
            log.info("plan written by %s", video_plan.llm_provider)
        else:
            log.warning("no LLM answer was usable; using the rule-based plan")
    # Sound edits get their audio replaced in the app, so speech gaps mean nothing there: zooms only.
    # The plan step decides the rules, the layout and the picture size. The build below only follows them.
    try:
        rules = (
            guidelines.Rules.from_dict(json.loads(args.rules.read_text(encoding="utf-8")))
            if getattr(args, "rules", None)
            else planner.plan_rules(spec, result.archetype, bool(getattr(args, "lyrics", False)), getattr(args, "guidelines", None))
        )
    except (OSError, json.JSONDecodeError, guidelines.GuidelineError) as exc:
        log.error("%s", exc)
        return 4
    try:
        planner.apply_brief_extras(video_plan, spec, getattr(args, "cast", ""), getattr(args, "title", ""), getattr(args, "cta_index", 0))
    except ValueError as exc:
        log.error("%s", exc)
        return 4
    line = getattr(args, "caption_line", "")
    if isinstance(line, str) and line.strip():
        video_plan.caption_body = planner.ensure_keywords(spec, line.strip())
        video_plan.caption = planner.build_caption(spec, video_plan.caption_body, video_plan.extra_hashtags)
    layout, canvas = planner.decide_layout(rules, int(info["width"]), int(info["height"]), args.layout)
    video_plan.layout, video_plan.canvas, video_plan.rules = layout, list(canvas), rules.to_dict()
    video_plan.notes += [f"guideline: {line}" for line in rules.applied]
    if getattr(args, "story", None):
        try:
            video_plan.story = json.loads(args.story.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            log.error("cannot read the story plan %s: %s", args.story, exc)
            return 4
    cut_segments = [] if result.archetype == "sound_edit" else segments
    if getattr(args, "lyrics", False) and segments:
        # The footage was cut to the song: keep all of it, and let the first lyric line be the hook.
        video_plan.start, video_plan.end = 0.0, round(info["duration"], 2)
        video_plan.hook_text = planner.hook_from_text(segments[0].text) or segments[0].text
        video_plan.notes.append("captions and hook are the song's lyrics")
    retention_plan = retention.plan_retention(
        spec, cut_segments, video_plan.start, video_plan.end, args.retention, planner.has_burned_text(spec, args.footage)
    )
    for note in retention_plan.notes:
        log.info("retention: %s", note)

    try:
        watermark = make_watermark(args, spec)
    except ValueError as exc:
        log.error("%s", exc)
        return 4

    video_path = out_dir / "video.mp4"
    try:
        decided = build_video(
            args.footage, video_path, video_plan.start, video_plan.end, "" if getattr(args, "lyrics", False) else video_plan.hook_text,
            segments if getattr(args, "lyrics", False) else cut_segments, video_plan.layout, video_plan.overlays, watermark, retention_plan,
            tuple(video_plan.canvas) if video_plan.canvas else None, int(rules.quality.get("crf", 20)), video_plan.cta,  # a sound edit gets new audio, so no speech subtitles
        )
        video_plan.retention = decided["retention"]
        video_plan.watermark = decided["watermark"]
        video_plan.layout = decided["layout"]
        if decided["crop"]:
            video_plan.notes.append("trimmed black bars from the source picture")
        video_plan.notes.append(f"layout: {decided['layout']}")
        final_info = probe(video_path)
    except BuildError as exc:
        log.error("%s", exc)
        return 5

    spoken = planner.window_text(segments, video_plan.start, video_plan.end)
    report = qa.summarise(qa.run_checks(spec, video_plan, final_info, spoken, language, video_path), spec, video_plan)
    _write(out_dir / "plan.json", json.dumps(video_plan.to_dict(), indent=2, ensure_ascii=False))
    _write(out_dir / "caption.txt", video_plan.caption + "\n")
    if reach_plan:
        _write(out_dir / "reach.json", json.dumps(reach_plan, indent=2, ensure_ascii=False))
        first = next((w for w in reach_plan["posting_windows"] if w["slots"]), None)
        if first:
            log.info("reach: extra tags %s; first window %s %s", reach_plan["hashtags"]["extra"] or "none", first["label"], first["slots"][0]["local"])
    _write(out_dir / "qa.json", json.dumps(report, indent=2))
    if not getattr(args, "flat_out", False):
        print(f"video={video_path} qa_passed={report['passed']}")
    return 0 if report["passed"] else 1


COMMANDS = {"auto", "make-video", "footage"}


def main(argv: Optional[List[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    argv = list(sys.argv[1:] if argv is None else argv)
    # `campaign-to-video page.html` is the same as `campaign-to-video auto page.html`
    if argv and argv[0] not in COMMANDS and not argv[0].startswith("-"):
        argv.insert(0, "auto")
    args = _parser().parse_args(argv)
    if args.command == "make-video":
        return make_video(args)
    if args.command == "footage":
        return footage(args)
    from . import auto  # imported here because auto itself uses this module

    if args.command == "auto":
        return auto.run_auto(args)
    return 2


if __name__ == "__main__":
    sys.exit(main())
