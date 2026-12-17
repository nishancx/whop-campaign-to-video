"""One command: a campaign URL goes in, finished videos come out.

Steps: read the campaign, stop early if it cannot be done safely, get the footage the brief provides,
pick clips, build each video, check it against the rules, and put the results in one folder.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import cli, download, extract, ingest, lyrics, montage, pick, reach, sourcing, transcribe
from .llm import build_client
from .models import CampaignSpec
from .route import route

log = logging.getLogger("campaign_to_video")

EXIT_OK = 0
EXIT_QA_FAILED = 1
EXIT_INGEST = 2
EXIT_BLOCKED = 3
EXIT_NO_FOOTAGE = 4
EXIT_NEEDS_SOURCE = 5
EXIT_NOTHING_MADE = 6

SOURCE_HELP = """\
That is the logged-out view of the campaign. The site hides the brief's reference documents and most
of its rules from it, and the tool needs them to follow the brief, so it stopped.

Save the page source while you are logged in:
  1. Open the campaign on contentrewards.com while logged in.
  2. Open the browser console and run:  copy(await (await fetch(location.href)).text())
  3. In a terminal, save it:  pbpaste > page.html
  4. Run:  ./campaign-to-video page.html

To go on without it anyway, add --partial. The video is then marked as not fully checked."""


@dataclass
class Made:
    """One finished video."""

    video: Path
    caption: Path
    checklist: Path
    seconds: float
    qa_passed: bool
    failed: List[str] = field(default_factory=list)
    window: str = ""


def _step(number: int, total: int, text: str) -> None:
    print(f"[{number}/{total}] {text}", flush=True)


def slugify(name: str, limit: int = 28) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", reach.ascii_fold(name).lower()).strip("-")
    return (slug[:limit].strip("-")) or "campaign"


def _passthrough(args: Any) -> List[str]:
    """Options that go straight to the per-video build."""
    out = ["--layout", args.layout, "--overlays", args.overlays, "--retention", args.retention]
    if args.watermark:
        out += ["--watermark", str(args.watermark), "--watermark-position", args.watermark_position]
        out += ["--watermark-scale", str(args.watermark_scale), "--watermark-opacity", str(args.watermark_opacity)]
    if args.regions:
        out += ["--regions", args.regions]
    if args.max_hashtags is not None:
        out += ["--max-hashtags", str(args.max_hashtags)]
    return out


def _posting_window(work: Path) -> str:
    try:
        plan = json.loads((work / "reach.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return ""
    for window in plan.get("posting_windows", []):
        if window.get("slots"):
            return f"{window['label']}: {window['slots'][0]['local']} ({window['timezone']})"
    return ""


def _write_checklist(path: Path, spec: CampaignSpec, report: Dict[str, Any], window: str, source: Optional[Dict[str, Any]] = None, notes: Optional[List[str]] = None) -> None:
    lines = [f"{spec.name}", ""]
    if source:
        lines += [
            "FOOTAGE WAS FOUND BY SEARCH (licence not checked; skipped any video that says it is AI-generated, but cannot see AI footage that does not say so):",
            f"  - {source.get('title') or source.get('id')}",
            f"  - {source.get('channel') or 'unknown channel'} on {source.get('provider')}: {source.get('url')}",
            "",
        ]
    if notes:
        lines += ["HOW THIS VIDEO WAS MADE:"] + [f"  - {n}" for n in notes] + [""]
    failed = [c for c in report.get("checks", []) if not c.get("ok")]
    if failed:
        lines.append("FAILED CHECKS (fix before posting):")
        lines += [f"  - {c['name']}: {c.get('detail', '')}" for c in failed]
        lines.append("")
    lines.append("CONFIRM BY HAND BEFORE POSTING:")
    lines += [f"  - {item}" for item in report.get("manual_review", [])] or ["  - nothing extra"]
    if window:
        lines += ["", f"SUGGESTED POSTING TIME (a general habit, not measured for your account): {window}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _deliver(work: Path, ready: Path, base: str, spec: CampaignSpec, source: Optional[Dict[str, Any]] = None, notes: Optional[List[str]] = None) -> Made:
    ready.mkdir(parents=True, exist_ok=True)
    video, caption, checklist = ready / f"{base}.mp4", ready / f"{base}.txt", ready / f"{base}.checklist.txt"
    shutil.copy2(work / "video.mp4", video)
    shutil.copy2(work / "caption.txt", caption)
    report = json.loads((work / "qa.json").read_text(encoding="utf-8"))
    window = _posting_window(work)
    _write_checklist(checklist, spec, report, window, source, notes)
    from .build import probe

    return Made(
        video, caption, checklist, probe(video)["duration"], bool(report["passed"]),
        [c["name"] for c in report["checks"] if not c["ok"]], window,
    )


def _search_footage(args: Any, spec: CampaignSpec, folder: Path, llm: Any) -> None:
    """Find footage by search, when the brief gives none or the user asks for more."""
    if spec.provided_footage_only or spec.official_footage_only:
        log.warning("the brief says to use only the footage it provides, so no footage is searched for")
        return
    known = set()
    try:
        known = {str(r.get("id")) for r in json.loads((folder / "sources.json").read_text(encoding="utf-8"))}
    except (OSError, json.JSONDecodeError):
        pass
    queries = [q.strip() for q in args.queries.split(";") if q.strip()] if args.queries else None
    want = max(args.count, 1) + (1 if args.count > 1 else 0)
    print("      the brief gives no footage: searching for it", flush=True)
    try:
        sourcing.find_footage(
            spec, folder, want, llm=llm, queries=queries, used=known,
            max_bytes=min(args.max_mb, sourcing.DEFAULT_MAX_BYTES // (1024 * 1024)) * 1024 * 1024,
            per_query=args.find_per_query,
        )
    except sourcing.SourcingError as exc:
        log.warning("%s", exc)


def _get_footage(args: Any, spec: CampaignSpec, folder: Path, llm: Any = None) -> List[pick.Clip]:
    clips = pick.scan_clips(folder)
    if not clips and not args.no_download and not args.footage_dir:
        candidates = download.plan_downloads(spec.footage_links)
        todo = [c for c in candidates if c.supported][: max(args.link_limit, 0)]
        for cand in todo:
            print(f"      downloading {cand.kind}: {cand.url[:80]}", flush=True)
            try:
                download.download(cand, folder, args.max_mb * 1024 * 1024, max_files=args.files_per_folder)
            except download.DownloadError as exc:
                log.warning("%s", exc)
        for cand in candidates:
            if not cand.supported:
                log.warning("cannot download automatically (%s): %s", cand.note or cand.kind, cand.url[:100])
        clips = pick.scan_clips(folder)
    if (args.find or not clips) and not args.no_find and not args.footage_dir:
        _search_footage(args, spec, folder, llm)
        clips = pick.scan_clips(folder)
    return clips


def montage_wanted(args: Any, spec: CampaignSpec, archetype: str) -> bool:
    """A sound edit that tells a story: several shots in order, with the song's lyrics."""
    mode = getattr(args, "montage", "auto")
    if mode == "off":
        return False
    if spec.provided_footage_only or spec.official_footage_only:
        return False
    if mode == "on":
        return True
    return archetype == "sound_edit" and not spec.footage_links and not args.footage_dir and not args.no_find


def _montage_sources(args: Any, spec: CampaignSpec, folder: Path, llm: Any, used: Optional[set] = None) -> List[pick.Clip]:
    """Long videos to cut a montage from. Ones not used before come first; if there are none, search for new ones."""
    used = used or set()

    def long_clips(unused_only: bool) -> List[pick.Clip]:
        return [c for c in pick.scan_clips(folder) if c.duration >= sourcing.MONTAGE_MIN_SECONDS and not (unused_only and c.key in used)]

    clips = long_clips(True)
    if not clips and not args.no_find:
        known = set()
        try:
            known = {str(r.get("id")) for r in json.loads((folder / "sources.json").read_text(encoding="utf-8"))}
        except (OSError, json.JSONDecodeError):
            pass
        queries = [q.strip() for q in args.queries.split(";") if q.strip()] if args.queries else None
        print("      searching for a long English-language compilation to cut the story from", flush=True)
        try:
            sourcing.find_footage(
                spec, folder, max(args.count, 1), llm=llm, queries=queries, used=known, montage=True,
                max_bytes=min(args.max_mb, sourcing.DEFAULT_MAX_BYTES // (1024 * 1024)) * 1024 * 1024, per_query=args.find_per_query,
            )
        except sourcing.SourcingError as exc:
            log.warning("%s", exc)
        clips = long_clips(True) or long_clips(False)  # reuse an old source only when nothing new could be found
    clips.sort(key=lambda c: abs(c.duration - sourcing.MONTAGE_IDEAL_SECONDS))
    return clips


def run_montage(args: Any, spec: CampaignSpec, raw: Dict[str, Any], url: str, llm: Any, folder: Path, started: float) -> int:
    total = 5
    _step(3, total, "Getting the song's lyrics and a long video to cut the story from")
    lyric: Optional[lyrics.Lyrics] = None
    try:
        lyric = lyrics.get_lyrics(spec, args.cache, args.whisper_model, args.song_seconds, args.lyrics_file)
        print(f"      lyrics for {lyric.title!r}: {len(lyric.segments)} lines from {lyric.source}", flush=True)
    except lyrics.LyricsError as exc:
        log.warning("no lyric captions: %s", exc)
    length = lyric.length if lyric else args.song_seconds
    length = max(length, (spec.min_len or 0.0) + 1.0)
    used = pick.load_used(args.cache, spec.campaign_id)
    clips = _montage_sources(args, spec, folder, llm, used)
    chosen = clips[: max(args.count, 1)]
    if not chosen:
        print("\nNo long video was found to cut a story from. Put a compilation in this folder, or pass --queries:")
        print(f"  {folder}")
        return EXIT_NO_FOOTAGE
    print(f"      {len(clips)} long video(s) found, using {len(chosen)}", flush=True)

    _step(4, total, "Cutting the story and building the video")
    made: List[Made] = []
    ready = args.out / "ready"
    base_name = f"{slugify(spec.name)}-{spec.campaign_id[:8]}"
    parser = cli._parser()
    for index, clip in enumerate(chosen, 1):
        print(f"      {clip.path.name} ({clip.duration:.0f}s): {args.shots} shots in time order", flush=True)
        work = args.out / "work" / spec.campaign_id / f"{index}-{slugify(clip.path.stem, 30)}"
        work.mkdir(parents=True, exist_ok=True)
        song = None
        if lyric and lyric.audio and not args.silent:
            try:
                song = lyrics.song_clip(lyric.audio, lyric.window_start, length, work / "song.m4a")
            except lyrics.LyricsError as exc:
                log.warning("the video will be silent: %s", exc)
        try:
            story, picks = montage.make_story_clip(clip.path, work / "story.mp4", length, args.shots, audio=song)
        except montage.MontageError as exc:
            log.warning("no montage from %s: %s", clip.path.name, exc)
            continue
        build_args = ["make-video", url, "--footage", str(story), "--cache", str(args.cache), "--out", str(work), "--flat-out"]
        if lyric:
            (work / "lyrics.json").write_text(lyric.to_json(), encoding="utf-8")
            build_args += ["--transcript", str(work / "lyrics.json"), "--lyrics"]
        if llm is not None:
            build_args += ["--llm"]
            if args.llm_provider:
                build_args += ["--llm-provider", args.llm_provider]
        build_args += _passthrough(args)
        code = cli.make_video(parser.parse_args(build_args), preloaded=(raw, spec))
        used.add(clip.key)
        if not (work / "video.mp4").is_file():
            log.warning("no video came from %s (exit code %s)", clip.path.name, code)
            continue
        notes = [f"a story of {len(picks)} shots in time order, cut from the compilation named below"]
        notes += lyric.notes if lyric else ["no lyric captions were made; add them by hand if the brief wants lyrics"]
        if song:
            notes.append("the song's audio is in the file, cut at the end of a sung line. In the posting app pick the official sound and set the original sound to zero, so only one song plays")
        else:
            notes.append("the file is silent: add the official sound in the posting app")
        made.append(_deliver(work, ready, f"{base_name}-{index}", spec, sourcing.source_for(clip.path.parent, clip.path.name), notes))
    pick.save_used(args.cache, spec.campaign_id, used)
    return _finish(args, made, started)


def _finish(args: Any, made: List[Made], started: float) -> int:
    _step(5, 5, "Done")
    if not made:
        print("\nNo video was made. Run again with the messages above in mind.")
        return EXIT_NOTHING_MADE
    for item in made:
        status = "QA passed" if item.qa_passed else "QA FAILED: " + ", ".join(item.failed)
        print(f"\n  video     {item.video}  ({item.seconds:.0f}s, {status})")
        print(f"  caption   {item.caption}")
        print(f"  checklist {item.checklist}")
        if item.window:
            print(f"  post at   {item.window}")
    print(f"\nTook {time.time() - started:.0f}s. Read the checklist files before you post.")
    if args.open and sys.platform == "darwin":
        subprocess.run(["open", "-R", str(made[0].video)], check=False)
    return EXIT_OK if all(item.qa_passed for item in made) else EXIT_QA_FAILED


def _print_no_footage(spec: CampaignSpec, folder: Path) -> None:
    print("\nNo footage to work with.")
    if spec.footage_links:
        print("The brief's links need a manual download:")
        for url in spec.footage_links[:8]:
            print(f"  {url}")
        print(f"\nSave the clips into:\n  {folder}\nthen run the same command again.")
    else:
        print(f"The brief has no footage links. Put your own clips in:\n  {folder}\nthen run the same command again.")


def resolve_source(args: Any) -> Tuple[str, Optional[str]]:
    """The campaign URL and, when the user gave a saved page, its HTML.

    `source` is a saved page file (the URL is read from the page) or a campaign URL.
    """
    text = str(args.source)
    page_file = args.html or (Path(text).expanduser() if not text.startswith(("http://", "https://")) else None)
    html: Optional[str] = None
    if page_file is not None:
        try:
            html = Path(page_file).expanduser().read_text(encoding="utf-8")
        except OSError as exc:
            raise ingest.IngestError(f"cannot read the saved page {page_file}: {exc}") from exc
    if text.startswith(("http://", "https://")):
        return text, html
    if html is None:
        raise ingest.IngestError(f"{text} is not a campaign URL or a saved page file")
    campaign_id = ingest.find_campaign(html).get("id", "")
    if not campaign_id:
        raise ingest.IngestError("the saved page has no campaign id; is it a campaign page?")
    return f"https://contentrewards.com/c/campaigns/{campaign_id}", html


def run_auto(args: Any) -> int:
    started = time.time()
    total = 5
    _step(1, total, "Reading the campaign")
    try:
        url, html = resolve_source(args)
        raw = ingest.ingest(url, args.cache, html=html, ttl_hours=0.0 if args.refresh else 6.0)
    except ingest.IngestError as exc:
        log.error("%s", exc)
        return EXIT_INGEST
    if raw.get("restricted") and not args.partial:
        print(SOURCE_HELP)
        return EXIT_NEEDS_SOURCE
    if raw.get("restricted"):
        log.warning("running without the hidden reference documents and rules; the result will be marked unchecked")
    spec = extract.extract_heuristic(raw)

    llm = None
    if not args.no_llm:
        try:
            llm = build_client(args.llm_provider)
        except ValueError as exc:
            log.error("%s", exc)
            return EXIT_INGEST
    if llm is not None:
        spec = extract.llm_fill(spec, raw, llm)
        log.info("LLM: %s", llm.describe())

    _step(2, total, f"Checking the brief: {spec.name}")
    result = route(spec)
    for warning in result.warnings:
        if "--footage" in warning:
            continue  # that advice is for the make-video command; this one finds footage itself
        log.warning("%s", warning)
    if not result.ok:
        print("\nThis campaign cannot be automated safely:")
        for blocker in result.blockers:
            print(f"  - {blocker}")
        return EXIT_BLOCKED

    folder = args.footage_dir or (args.cache / "footage" / spec.campaign_id)
    if montage_wanted(args, spec, result.archetype):
        return run_montage(args, spec, raw, url, llm, folder, started)
    _step(3, total, "Getting footage")
    clips = _get_footage(args, spec, folder, llm)
    if not clips:
        _print_no_footage(spec, folder)
        return EXIT_NO_FOOTAGE
    used = pick.load_used(args.cache, spec.campaign_id)
    chosen = pick.choose(clips, spec, max(args.count, 1), used)
    if not chosen:
        print(f"\n{len(clips)} clip(s) found, but none fits the brief's length limits ({spec.min_len or 8}s or longer).")
        return EXIT_NO_FOOTAGE
    print(f"      {len(clips)} clip(s) found, using {len(chosen)}", flush=True)

    speech = not args.no_transcribe and transcribe.model_cached(args.whisper_model)
    if not args.no_transcribe and not speech:
        log.warning(
            "speech transcription skipped: faster-whisper or the '%s' model is not installed. "
            "Captions and the hook will not follow the speech",
            args.whisper_model,
        )

    _step(4, total, "Building videos")
    made: List[Made] = []
    ready = args.out / "ready"
    base_name = f"{slugify(spec.name)}-{spec.campaign_id[:8]}"
    parser = cli._parser()
    for index, clip in enumerate(chosen, 1):
        print(f"      clip {index}/{len(chosen)}: {clip.path.name} ({clip.duration:.0f}s)", flush=True)
        work = args.out / "work" / spec.campaign_id / f"{index}-{slugify(clip.path.stem, 30)}"
        build_args = ["make-video", url, "--footage", str(clip.path), "--cache", str(args.cache), "--out", str(work), "--flat-out"]
        if speech:
            build_args += ["--transcribe", "--whisper-model", args.whisper_model]
        if llm is not None:
            build_args += ["--llm"]
            if args.llm_provider:
                build_args += ["--llm-provider", args.llm_provider]
        build_args += _passthrough(args)
        code = cli.make_video(parser.parse_args(build_args), preloaded=(raw, spec))
        used.add(clip.key)
        if not (work / "video.mp4").is_file():
            log.warning("no video came from %s (exit code %s)", clip.path.name, code)
            continue
        made.append(_deliver(work, ready, f"{base_name}-{index}", spec, sourcing.source_for(clip.path.parent, clip.path.name)))
    pick.save_used(args.cache, spec.campaign_id, used)

    return _finish(args, made, started)
