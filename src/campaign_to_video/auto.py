"""One command: a campaign URL goes in, finished videos come out.

Steps: read the campaign, stop early if it cannot be done safely, get the footage the brief provides,
pick clips, build each video, check it against the rules, and put the results in one folder.
"""

from __future__ import annotations

import getpass
import json
import logging
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import auth, cli, download, extract, ingest, pick, transcribe
from .llm import build_client
from .models import CampaignSpec
from .route import route

log = logging.getLogger("campaign_to_video")

EXIT_OK = 0
EXIT_QA_FAILED = 1
EXIT_INGEST = 2
EXIT_BLOCKED = 3
EXIT_NO_FOOTAGE = 4
EXIT_NEEDS_LOGIN = 5
EXIT_NOTHING_MADE = 6

LOGIN_HELP = """\
The site hides this campaign's reference documents and most of its rules from visitors who are not
logged in. The tool needs them to follow the brief, so it stopped.

Fix it once:
  1. Open https://contentrewards.com in your browser and log in.
  2. Open the developer tools (Cmd+Option+I), go to the Network tab and reload the page.
  3. Click the first request (the page itself), find "Cookie" under Request Headers, and copy its value.
  4. Run:  ./campaign-to-video login   and paste it. The input is hidden.

The cookie stays on this computer in a file only you can read. It is sent only to contentrewards.com.
To try without it anyway, add --partial. The video is then marked as not fully checked."""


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
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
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


def _write_checklist(path: Path, spec: CampaignSpec, report: Dict[str, Any], window: str) -> None:
    lines = [f"{spec.name}", ""]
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


def _deliver(work: Path, ready: Path, base: str, spec: CampaignSpec) -> Made:
    ready.mkdir(parents=True, exist_ok=True)
    video, caption, checklist = ready / f"{base}.mp4", ready / f"{base}.txt", ready / f"{base}.checklist.txt"
    shutil.copy2(work / "video.mp4", video)
    shutil.copy2(work / "caption.txt", caption)
    report = json.loads((work / "qa.json").read_text(encoding="utf-8"))
    window = _posting_window(work)
    _write_checklist(checklist, spec, report, window)
    from .build import probe

    return Made(
        video, caption, checklist, probe(video)["duration"], bool(report["passed"]),
        [c["name"] for c in report["checks"] if not c["ok"]], window,
    )


def _get_footage(args: Any, spec: CampaignSpec, folder: Path) -> List[pick.Clip]:
    clips = pick.scan_clips(folder)
    if clips or args.no_download or args.footage_dir:
        return clips
    candidates = download.plan_downloads(spec.footage_links)
    todo = [c for c in candidates if c.supported][: max(args.link_limit, 0)]
    for cand in todo:
        print(f"      downloading {cand.kind}: {cand.url[:80]}", flush=True)
        try:
            download.download(cand, folder, args.max_mb * 1024 * 1024)
        except download.DownloadError as exc:
            log.warning("%s", exc)
    for cand in candidates:
        if not cand.supported:
            log.warning("cannot download automatically (%s): %s", cand.note or cand.kind, cand.url[:100])
    return pick.scan_clips(folder)


def _print_no_footage(spec: CampaignSpec, folder: Path) -> None:
    print("\nNo footage to work with.")
    if spec.footage_links:
        print("The brief's links need a manual download:")
        for url in spec.footage_links[:8]:
            print(f"  {url}")
        print(f"\nSave the clips into:\n  {folder}\nthen run the same command again.")
    else:
        print(f"The brief has no footage links. Put your own clips in:\n  {folder}\nthen run the same command again.")


def run_auto(args: Any) -> int:
    started = time.time()
    total = 5
    try:
        cookie = auth.load_cookie(args.cookie_file)
    except auth.AuthError as exc:
        log.error("%s", exc)
        return EXIT_INGEST

    _step(1, total, "Reading the campaign")
    try:
        raw = ingest.ingest(args.url, args.cache, cookie=cookie, ttl_hours=0.0 if args.refresh else 6.0)
    except ingest.IngestError as exc:
        log.error("%s", exc)
        return EXIT_INGEST
    if raw.get("restricted") and not args.partial:
        print(LOGIN_HELP)
        return EXIT_NEEDS_LOGIN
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
    _step(3, total, "Getting footage")
    clips = _get_footage(args, spec, folder)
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
        build_args = ["make-video", args.url, "--footage", str(clip.path), "--cache", str(args.cache), "--out", str(work), "--flat-out"]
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
        made.append(_deliver(work, ready, f"{base_name}-{index}", spec))
    pick.save_used(args.cache, spec.campaign_id, used)

    _step(5, total, "Done")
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


def run_login(args: Any) -> int:
    """Save the user's session cookie, after checking that the site accepts it."""
    if sys.stdin.isatty():
        value = getpass.getpass("Paste the Cookie value (nothing will show as you type): ")
    else:
        value = sys.stdin.readline()
    try:
        cleaned = auth.clean_cookie(value)
    except auth.AuthError as exc:
        log.error("%s", exc)
        return EXIT_INGEST
    try:
        status = ingest.is_logged_in(ingest.fetch("https://contentrewards.com/c/discover", cookie=cleaned))
    except ingest.IngestError as exc:
        log.error("could not check the cookie: %s", exc)
        return EXIT_INGEST
    if status is False:
        print("The site still sees you as logged out. The cookie is wrong or has expired, so it was not saved.")
        return EXIT_INGEST
    path = auth.save_cookie(cleaned, args.cookie_file)
    if status is True:
        print(f"Logged in. Saved to {path} (readable only by you).")
    else:
        print(f"Saved to {path} (readable only by you), but the site gave no login signal to confirm it.")
    return EXIT_OK
