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
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import advisor as advising, cli, director, download, episodes, extract, guidelines, ingest, lyrics, montage, pick, reach, sourcing, stories, transcribe
from . import plan as planner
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
    provided: bool = False  # cut from the campaign's own footage, whose logos and subtitles are the brand's business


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
        [c["name"] for c in report["checks"] if not c["ok"]], window, provided=source is None,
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
    # A clipping campaign that gives its own footage is never filled with other videos from a search.
    own_show = "clipping" in spec.allowed_formats and bool(spec.footage_links)
    if (args.find or (not clips and not own_show)) and not args.no_find and not args.footage_dir:
        _search_footage(args, spec, folder, llm)
        clips = pick.scan_clips(folder)
    return _cut_long_episodes(args, folder, clips)


def _cut_long_episodes(args: Any, folder: Path, clips: List[pick.Clip]) -> List[pick.Clip]:
    """A whole episode is too long to use as a clip: cut its loudest moments and use those."""
    long_ones = [c for c in clips if getattr(c, "duration", 0.0) > pick.MAX_SECONDS]
    for clip in long_ones:
        print(f"      {clip.path.name} is {clip.duration / 60:.0f} minutes: cutting its loudest moments", flush=True)
        try:
            episodes.cut_moments(clip.path, folder / "moments", max(args.count * 2, 4))
        except episodes.EpisodeError as exc:
            log.warning("%s", exc)
    return pick.scan_clips(folder) if long_ones else clips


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


def make_advisor(args: Any) -> Optional[advising.Advisor]:
    model = getattr(args, "advisor", None)
    return advising.Advisor(model, getattr(args, "status_file", None)) if isinstance(model, str) and model else None


def _picture_verifier(cache: Path, notes: List[str], rules: Dict[str, Any]) -> Any:
    """A check for sourcing, run on the downloaded file: the picture size, burned-in subtitles and watermarks,
    as the rules ask. None when the rules ask for none of them."""
    height = int(rules.get("fallback_min_height") or rules.get("min_height") or 0)
    subtitles, marks = bool(rules.get("no_burned_subtitles")), bool(rules.get("no_watermarks"))
    if not (height or subtitles or marks):
        return None
    from . import build, ocr

    def note(text: str) -> None:
        if text not in notes:
            notes.append(text)

    def verify(path: Path) -> Optional[str]:
        if height:
            try:
                info = build.probe(path)
                grade = sourcing.picture_grade(int(info["width"]), int(info["height"]))
                if grade < height:
                    return f"the file is only {grade}p, and the rules ask for {height}p or better"
            except build.BuildError as exc:
                return f"the file cannot be read ({exc})"
        if marks:
            found, detail = ocr.fixed_mark(path)
            if found is None:
                note(f"the watermark check could not run ({detail}); look for a logo in the corners")
            elif found:
                return f"it has a watermark: {detail}"
        if subtitles:
            found, detail = ocr.burned_subtitles(path, cache=cache)
            if found is None:
                note(f"the subtitle check could not run ({detail}); look at the source for burned-in subtitles")
            elif found:
                return f"subtitles are burned into the picture ({detail})"
        return None

    return verify


def _stream_check(cache: Path, rules: Dict[str, Any]) -> Any:
    """A check before downloading: fetch a few short pieces and look for what the rules refuse.
    None if nothing to check. It always says when it could not look, so a silent gap is never taken as clean."""
    marks, subtitles = bool(rules.get("no_watermarks")), bool(rules.get("no_burned_subtitles"))
    if not (marks or subtitles):
        return None
    from . import ocr

    def check(item: Any) -> Optional[str]:
        with tempfile.TemporaryDirectory(prefix="campaign-pieces-") as tmp:
            looked, why = ocr.check_samples(sourcing.download_samples(item, Path(tmp)), marks, subtitles, cache)
        if not looked:
            log.warning("%s: not checked before download; it is checked after", item.title[:50] or item.id)
        elif not why:
            log.info("%s: samples look clean, downloading", item.title[:50] or item.id)
        return why

    return check


def _story_source(
    args: Any, spec: CampaignSpec, rules: Any, folder: Path, llm: Any, notes: List[str], max_titles: int = 10,
    accept: Optional[Any] = None,
) -> Optional[Tuple[List[pick.Clip], Dict[str, Any], List[Dict[str, Any]]]]:
    """One movie or TV series and its footage: a long compilation, or else several separate scenes of it.
    The plan's rules decide what is acceptable. Returns (clips in story order, story plan, source records),
    or None when no title gave a usable source."""
    used_titles = stories.load_used(args.cache, spec.campaign_id)

    def known_ids() -> set:
        try:
            return {str(r.get("id")) for r in json.loads((folder / "sources.json").read_text(encoding="utf-8"))}
        except (OSError, json.JSONDecodeError):
            return set()

    print("      choosing one movie or TV series for the story", flush=True)
    named = stories.parse_titles(getattr(args, "titles", None) if isinstance(getattr(args, "titles", None), str) else "", used_titles)
    works = named or stories.discover_works(spec, sourcing.matching_themes(spec), used_titles, cache=args.cache)
    if not works:
        log.warning("no film or TV titles could be found for this brief")
        return None
    helper = make_advisor(args)
    rule_check = _picture_verifier(args.cache, notes, rules.source)

    def verifier(path: Path) -> Optional[str]:
        reason = rule_check(path) if rule_check else None
        if reason or helper is None:
            return reason
        ok, problem = helper.judge(path, advising.SOURCE_QUESTION, "check source")
        return None if ok else f"the local model: {problem}"

    max_bytes = min(args.max_mb, sourcing.DEFAULT_MAX_BYTES // (1024 * 1024)) * 1024 * 1024
    per_query = max(args.find_per_query, int(rules.source.get("results_per_search") or 0))
    min_scenes, max_scenes = int(rules.source.get("min_scenes") or 4), int(rules.source.get("max_scenes") or 8)

    def clips_of(records: List[Dict[str, Any]]) -> List[pick.Clip]:
        by_name = {c.path.name: c for c in pick.scan_clips(folder)}
        return [by_name[r["file"]] for r in records if r.get("file") in by_name]

    def attempt(work: Any, scenes: bool) -> Optional[Tuple[List[pick.Clip], List[Dict[str, Any]]]]:
        source_rules = dict(rules.source)
        extra: Dict[str, Any] = {"montage": True}
        count = 1
        if scenes:
            source_rules["require_any_words"] = []  # a single scene does not call itself a compilation
            if work.relationship:
                source_rules["require_mood_words"] = []  # the happy scenes are not titled "sad"
            source_rules["reject_words"] = list(source_rules.get("reject_words") or []) + list(source_rules.get("scene_reject_words") or [])
            extra = {"montage": False, "queries": stories.scene_queries(work), "providers": ["youtube", "studios"]}
            count = max_scenes
        extra["precheck"] = _stream_check(args.cache, rules.source)
        if helper:
            helper.status("search", f"{work.title} ({'separate scenes' if scenes else 'compilation'})")
            extra["screen"] = lambda found: helper.screen(work.title, found)
        try:
            records = sourcing.find_footage(
                spec, folder, count, llm=llm, used=known_ids(), rules=source_rules, work=work, verifier=verifier if rule_check or helper else None,
                max_bytes=max_bytes, per_query=per_query, **extra,
            )
        except sourcing.SourcingError as exc:
            log.warning("%s: %s", work.title, exc)
            return None
        clips = clips_of(records)
        if len(clips) < (min_scenes if scenes else 1):
            log.warning("%s: only %d usable scene(s), and a story needs %d", work.title, len(clips), min_scenes)
            return None
        return clips, records

    modes = [False, True] if rules.source.get("scenes_fallback") else [False]
    if accept is not None:
        modes = [True]  # the director needs both the happy scenes and the loss: separate scenes chosen by relationship
    for scenes in modes:  # every title is tried for a compilation before any is built from separate scenes
        queue, tried = list(works[:max_titles]), []
        while queue and len(tried) < max_titles:
            work = queue.pop(0)
            tried.append(work.title)
            print(f"      trying {work.kind}: {work.title}" + (" (separate scenes)" if scenes else ""), flush=True)
            got = attempt(work, scenes)
            if got is None:
                if helper and queue:  # change the plan in the middle of the run
                    left = [(w.title, w.kind) for w in queue]
                    changed = helper.change_titles(spec.description[:300], tried, left, f"nothing usable for {work.title}")
                    queue = [stories.Work(t, k) for t, k in changed if t.lower() not in used_titles]
                    ahead = {w.title.lower() for w in queue}
                    works[:] = queue + [w for w in works if w.title.lower() not in ahead]  # the next method uses the new order
                continue
            clips, records = got
            if accept is not None and not accept(clips, [str(r.get("title") or "") for r in records]):
                continue
            if scenes:
                order = stories.scene_order([str(r.get("title") or "") for r in records])
                clips, records = [clips[k] for k in order], [records[k] for k in order]
            stories.save_used(args.cache, spec.campaign_id, used_titles | {work.title.lower()})
            story = {
                "work": work.title, "kind": work.kind, "mode": "scenes" if scenes else "compilation",
                "source_title": records[0].get("title"), "source_url": records[0].get("url"),
                "sources": [{"title": r.get("title"), "url": r.get("url")} for r in records],
                "source_matches_work": all(stories.title_matches(str(r.get("title") or ""), work.title) for r in records),
                "source_height": records[0].get("height") or None,
            }
            return clips, story, records
    return None


def run_montage(args: Any, spec: CampaignSpec, raw: Dict[str, Any], url: str, llm: Any, folder: Path, started: float) -> int:
    total = 5
    _step(3, total, "Planning the story, finding the song's lyrics and one movie or series to cut it from")
    # The plan step comes first: it turns the guidelines and the brief into rules. Everything below follows them.
    try:
        rules = planner.plan_rules(spec, "sound_edit", True, getattr(args, "guidelines", None))
    except guidelines.GuidelineError as exc:
        log.error("%s", exc)
        return EXIT_INGEST
    for line in rules.applied:
        print(f"      rule: {line}", flush=True)
    lyric: Optional[lyrics.Lyrics] = None
    try:
        lyric = lyrics.get_lyrics(spec, args.cache, args.whisper_model, args.song_seconds, args.lyrics_file)
        print(f"      lyrics for {lyric.title!r}: {len(lyric.segments)} lines from {lyric.source}", flush=True)
    except lyrics.LyricsError as exc:
        log.warning("no lyric captions: %s", exc)
    length = lyric.length if lyric else args.song_seconds
    length = max(length, (spec.min_len or 0.0) + 1.0)
    shots = int(args.shots or rules.story.get("shots") or 8)
    notes: List[str] = []
    who = getattr(args, "director", "off")
    who = who if who in ("claude", "local") and lyric is not None else ""
    edited: Dict[str, Any] = {}
    looks = [0]

    def accept(clips: List[pick.Clip], titles: List[str]) -> bool:
        """Let the director look at these scenes and cut the edit. False sends the search to the next title."""
        if looks[0] >= (director.MAX_LOOKS if who == "claude" else 4):
            return False
        looks[0] += 1
        place = args.out / "work" / spec.campaign_id / "director"
        song_file = None
        try:
            if lyric.audio and not args.silent:
                song_file = lyrics.song_clip(lyric.audio, lyric.window_start, length, place / "song.m4a", float(rules.audio.get("fade_out_seconds", 0.4)))
            edited.update(director.direct(
                [(c.path, t) for c, t in zip(clips, titles)], lyric.segments, length, f"{lyric.title!r}: {spec.description[:200]}",
                place / "edit.mp4", place, who, song_file, args.cache, int(rules.quality.get("crf", 17)),
            ))
        except (director.DirectorError, montage.MontageError, lyrics.LyricsError) as exc:
            log.warning("the director turned these scenes down: %s", exc)
            return False
        edited["file"] = place / "edit.mp4"
        return True

    found = None if args.no_find else _story_source(args, spec, rules, folder, llm, notes, accept=accept if who else None)
    if found is None:
        print("\nNo single movie or TV series gave a usable source (English, 1080p or better, no burned-in subtitles).")
        print("Put one long video of a single title in this folder, or pass --queries:")
        print(f"  {folder}")
        return EXIT_NO_FOOTAGE
    clips, story, records = found
    clip, record = clips[0], records[0]
    print(f"      {story['kind']}: {story['work']} - {len(clips)} {story['mode']} file(s), {sum(c.duration for c in clips):.0f}s", flush=True)

    _step(4, total, "Cutting the story and building the video")
    made: List[Made] = []
    ready = args.out / "ready"
    base_name = f"{slugify(spec.name)}-{spec.campaign_id[:8]}"
    parser = cli._parser()
    index = 1
    work = args.out / "work" / spec.campaign_id / f"{index}-{slugify(clip.path.stem, 30)}"
    work.mkdir(parents=True, exist_ok=True)
    song = None
    if lyric and lyric.audio and rules.audio.get("song_audio", True) and not args.silent:
        try:
            song = lyrics.song_clip(lyric.audio, lyric.window_start, length, work / "song.m4a", float(rules.audio.get("fade_out_seconds", 0.4)))
        except lyrics.LyricsError as exc:
            log.warning("the video will be silent: %s", exc)
    print(f"      {shots} shots in time order from {story['work']}", flush=True)
    try:
        if edited:
            storyclip = edited["file"]
            picks = [montage.Excerpt(b["start"], b["length"]) for b in edited["beats"]]
        elif story["mode"] == "scenes":
            storyclip, picks = montage.make_story_from_scenes([c.path for c in clips], work / "story.mp4", length, shots, audio=song, crf=int(rules.quality.get("crf", 17)))
        else:
            storyclip, picks = montage.make_story_clip(clip.path, work / "story.mp4", length, shots, audio=song, crf=int(rules.quality.get("crf", 17)))
    except montage.MontageError as exc:
        log.warning("no montage from %s: %s", clip.path.name, exc)
        pick.save_used(args.cache, spec.campaign_id, pick.load_used(args.cache, spec.campaign_id) | {c.key for c in clips})
        _review(args, made, spec.description or spec.name)
        return _finish(args, made, started)
    arc = rules.story.get("arc") or []
    # the first shot opens the arc and the last closes it
    story["beats"] = [
        {"shot": i + 1, "role": arc[round(i * (len(arc) - 1) / max(len(picks) - 1, 1))] if arc else "", "start": p.start, "length": p.length}
        for i, p in enumerate(picks)
    ]
    (work / "rules.json").write_text(json.dumps(rules.to_dict(), indent=2), encoding="utf-8")
    (work / "story.json").write_text(json.dumps(story, indent=2, ensure_ascii=False), encoding="utf-8")
    build_args = ["make-video", url, "--footage", str(storyclip), "--cache", str(args.cache), "--out", str(work), "--flat-out",
                  "--rules", str(work / "rules.json"), "--story", str(work / "story.json")]
    if lyric:
        (work / "lyrics.json").write_text(lyric.to_json(), encoding="utf-8")
        build_args += ["--transcript", str(work / "lyrics.json"), "--lyrics"]
    if llm is not None:
        build_args += ["--llm"]
        if args.llm_provider:
            build_args += ["--llm-provider", args.llm_provider]
    build_args += _passthrough(args)
    if edited:
        build_args += ["--retention", "off"]  # the director already moves the camera and places the cuts
        if edited.get("caption"):
            build_args += ["--caption-line", edited["caption"]]
    code = cli.make_video(parser.parse_args(build_args), preloaded=(raw, spec))
    used = pick.load_used(args.cache, spec.campaign_id)
    used.update(c.key for c in clips)
    pick.save_used(args.cache, spec.campaign_id, used)
    if not (work / "video.mp4").is_file():
        log.warning("no video came from %s (exit code %s)", clip.path.name, code)
        _review(args, made, spec.description or spec.name)
        return _finish(args, made, started)
    how = [f"a story of {len(picks)} shots in time order, all from one {story['kind']}: {story['work']}"]
    if edited:
        how = [f"edited by a director model that looked at {edited['shots_seen']} shots of {story['work']}",
               f"relationship: {edited['relationship']}", f"story: {edited['story']}"]
    how += [f"  shot {b['shot']}: {b['role']}" for b in story["beats"]]
    if story["mode"] == "scenes":
        how.append("cut from several separate scenes, ordered by episode number or by what their titles say; check that the order tells the story")
        how += [f"  scene: {r['title']} - {r['url']}" for r in story["sources"]]
    how += lyric.notes if lyric else ["no lyric captions were made; add them by hand if the brief wants lyrics"]
    how.append(
        "the song's audio is in the file, cut at the end of a sung line. In the posting app pick the official sound and set the original sound to zero, so only one song plays"
        if song else "the file is silent: add the official sound in the posting app"
    )
    how += notes + [f"guideline: {line}" for line in rules.applied]
    made.append(_deliver(work, ready, f"{base_name}-{index}", spec, record, how))
    _review(args, made, spec.description or spec.name)
    return _finish(args, made, started)


def _review(args: Any, made: List[Made], goal: str) -> None:
    """The advisor looks at every finished video. A rejected one counts as failed, so the planner can fix it."""
    helper = make_advisor(args)
    if helper is None:
        return
    for item in made:
        question = advising.PROVIDED_QUESTION if item.provided else advising.FINAL_QUESTION
        ok, problem = helper.judge(item.video, question.format(goal=goal[:200]), "final check")
        if not ok:
            item.qa_passed = False
            item.failed.append(f"local model: {problem}")
            with item.checklist.open("a", encoding="utf-8") as handle:
                handle.write(f"\nTHE LOCAL MODEL REJECTED THIS VIDEO: {problem}\n")
    helper.status("done", f"{sum(1 for m in made if m.qa_passed)} of {len(made)} video(s) passed")


def _finish(args: Any, made: List[Made], started: float) -> int:
    _step(5, 5, "Done")
    if not made:
        print("\nNo video was made. Run again with the messages above in mind.")
        return EXIT_NOTHING_MADE
    for item in made:
        status = "QA passed" if item.qa_passed else "QA FAILED: " + ", ".join(item.failed)
        print(f"\n  video     {item.video}  ({item.seconds:.0f}s, {status})")
        print(f"  caption   {item.caption}")
        for line in item.caption.read_text(encoding="utf-8").strip().splitlines():
            print(f"      {line}")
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
    login = getattr(args, "youtube_login", None)
    if isinstance(login, str) and login:
        try:
            download.set_login(login)
        except ValueError as exc:
            log.error("%s", exc)
            return EXIT_INGEST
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
        build_args += _passthrough(args) + ["--cta-index", str(index - 1)]
        if args.cast:
            build_args += ["--cast", args.cast]
        if args.title:
            build_args += ["--title", args.title]
        code = cli.make_video(parser.parse_args(build_args), preloaded=(raw, spec))
        used.add(clip.key)
        if not (work / "video.mp4").is_file():
            log.warning("no video came from %s (exit code %s)", clip.path.name, code)
            continue
        made.append(_deliver(work, ready, f"{base_name}-{index}", spec, sourcing.source_for(clip.path.parent, clip.path.name)))
    pick.save_used(args.cache, spec.campaign_id, used)

    _review(args, made, spec.description or spec.name)
    return _finish(args, made, started)
