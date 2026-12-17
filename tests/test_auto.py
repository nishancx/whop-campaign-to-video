import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from campaign_to_video import auto, cli, download, ingest, pick  # noqa: E402
from campaign_to_video.models import CampaignSpec  # noqa: E402

HAS_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
CID = "11111111-2222-3333-4444-555555555555"
URL = f"https://contentrewards.com/c/campaigns/{CID}"
DESCRIPTION = (
    "Clip the best moments from the official footage into short vertical clips for social media. "
    "Keep every clip positive, well edited and easy to follow for new viewers."
)


def make_page(logged_in=False, hidden=0, guidelines="Caption must include #Show. Minimum 5 seconds.", refs=None, extra=None):
    """A campaign page shaped like the real one: two query arrays, the first a decoy."""
    detail = {
        "id": CID, "name": "Example Show", "description": DESCRIPTION,
        "configuration": {
            "content": {"contentTypes": [{"name": "Clipping"}], "guidelines": guidelines},
            "referenceMaterial": refs or [],
            "payoutModel": [{"platform": "tiktok", "rate": 100, "minPayout": 100, "maxPayout": 1000}],
        },
    }
    if hidden:
        detail["briefCounts"] = {"references": hidden}
    detail.update(extra or {})
    me = {"id": "user_1"} if logged_in else None
    first = [{"queryKey": ["user", "me"], "state": {"data": me}}]
    second = [{"queryKey": ["orgs", "list"], "state": {"data": []}}, {"queryKey": ["campaigns", "detail", CID], "state": {"data": detail}}]
    flight = (
        '0:{"state":{"queries":' + json.dumps(first) + '}}\n'
        '1:{"props":{"state":{"queries":' + json.dumps(second) + "}}}"
    )
    return "<script>self.__next_f.push([1," + json.dumps(flight) + "])</script>"



class SlugTests(unittest.TestCase):
    def test_slug_folds_accents_and_stays_short(self):
        self.assertEqual(auto.slugify("Sophia Galaté - $2 per 1k Views"), "sophia-galate-2-per-1k-views")
        self.assertEqual(auto.slugify("Countdown NYE '26 | Repository Edits + Reposts"), "countdown-nye-26-repository")
        self.assertEqual(auto.slugify("!!!"), "campaign")
        self.assertLessEqual(len(auto.slugify("a" * 80)), 28)


class PageShapeTests(unittest.TestCase):
    def test_finds_detail_in_the_second_array(self):
        data = ingest.find_campaign(make_page())
        self.assertEqual(data["name"], "Example Show")

    def test_hidden_references_from_the_declared_count(self):
        raw = ingest.normalise_campaign(ingest.find_campaign(make_page(hidden=2)))
        self.assertEqual((raw["hidden_references"], raw["restricted"]), (2, True))

    def test_hidden_references_from_the_locked_field(self):
        raw = ingest.normalise_campaign(ingest.find_campaign(make_page(extra={"lockedReferences": 8})))
        self.assertEqual((raw["hidden_references"], raw["restricted"]), (8, True))

    def test_shown_references_are_not_hidden(self):
        refs = [{"mediaType": "external", "url": "https://drive.google.com/drive/folders/abc"}]
        raw = ingest.normalise_campaign(ingest.find_campaign(make_page(hidden=1, refs=refs)))
        self.assertFalse(raw["restricted"])

    def test_restricted_flag_reaches_the_spec_and_qa(self):
        from campaign_to_video import extract, qa
        from campaign_to_video.models import VideoPlan

        raw = ingest.normalise_campaign(ingest.find_campaign(make_page(hidden=1)))
        spec = extract.extract_heuristic(raw)
        self.assertTrue(spec.brief_restricted)
        checks = {c.name: c for c in qa.run_checks(spec, VideoPlan(hook_text="H"), {"width": 1080, "height": 1920, "duration": 20})}
        self.assertFalse(checks["brief_complete"].ok)
        spec.brief_restricted = False
        self.assertNotIn("brief_complete", {c.name for c in qa.run_checks(spec, VideoPlan(hook_text="H"), {"width": 1080, "height": 1920, "duration": 20})})




class IngestCacheTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cache = Path(self.tmp.name)
        self.calls = []

    def tearDown(self):
        self.tmp.cleanup()

    def fetcher(self, page):
        def fetch(url, cookie=None):
            self.calls.append((url, cookie))
            return page

        return fetch

    def test_ttl_reuses_the_cache(self):
        page = make_page()
        ingest.ingest(URL, self.cache, fetcher=self.fetcher(page), ttl_hours=6)
        ingest.ingest(URL, self.cache, fetcher=self.fetcher(page), ttl_hours=6)
        self.assertEqual(len(self.calls), 1)

    def test_no_ttl_always_fetches(self):
        page = make_page()
        ingest.ingest(URL, self.cache, fetcher=self.fetcher(page))
        ingest.ingest(URL, self.cache, fetcher=self.fetcher(page))
        self.assertEqual(len(self.calls), 2)

    def test_expired_cache_is_refetched(self):
        page = make_page()
        ingest.ingest(URL, self.cache, fetcher=self.fetcher(page), ttl_hours=6)
        cache_file = self.cache / CID / "raw.json"
        data = json.loads(cache_file.read_text())
        data["fetched_at"] = time.time() - 7 * 3600
        cache_file.write_text(json.dumps(data))
        ingest.ingest(URL, self.cache, fetcher=self.fetcher(page), ttl_hours=6)
        self.assertEqual(len(self.calls), 2)

    def test_corrupt_cache_is_ignored(self):
        (self.cache / CID).mkdir(parents=True)
        (self.cache / CID / "raw.json").write_text("{broken")
        with self.assertLogs("campaign_to_video.ingest", level="WARNING"):
            ingest.ingest(URL, self.cache, fetcher=self.fetcher(make_page()), ttl_hours=6)
        self.assertEqual(len(self.calls), 1)





def make_clip(path, seconds, size="270x480", audio=True):
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", f"color=c=0x405060:s={size}:r=15:d={seconds}"]
    if audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=300:duration={seconds}", "-c:a", "aac"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-shortest", str(path)]
    subprocess.run(cmd, check=True)


@unittest.skipUnless(HAS_FFMPEG, "ffmpeg and ffprobe are required")
class PickTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.folder = Path(cls.tmp.name)
        make_clip(cls.folder / "vertical_25.mp4", 25)
        make_clip(cls.folder / "vertical_12.mp4", 12)
        make_clip(cls.folder / "wide_25.mp4", 25, "480x270")
        make_clip(cls.folder / "short_3.mp4", 3)
        (cls.folder / "notes.txt").write_text("not a video")
        (cls.folder / "broken.mp4").write_bytes(b"not really a video")
        (cls.folder / ".hidden.mp4").write_bytes(b"x")
        cls.clips = pick.scan_clips(cls.folder)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def names(self, clips):
        return [c.path.name for c in clips]

    def test_scan_skips_junk_and_unreadable_files(self):
        self.assertEqual(sorted(self.names(self.clips)), ["short_3.mp4", "vertical_12.mp4", "vertical_25.mp4", "wide_25.mp4"])

    def test_too_short_clips_are_not_used(self):
        chosen = pick.choose(self.clips, CampaignSpec(), 10, set())
        self.assertNotIn("short_3.mp4", self.names(chosen))
        spec = CampaignSpec(min_len=2.0)
        self.assertIn("short_3.mp4", self.names(pick.choose(self.clips, spec, 10, set())))

    def test_vertical_near_the_target_length_ranks_first(self):
        self.assertEqual(self.names(pick.choose(self.clips, CampaignSpec(), 3, set())), ["vertical_25.mp4", "vertical_12.mp4", "wide_25.mp4"])

    def test_used_clips_rotate_out(self):
        first = pick.choose(self.clips, CampaignSpec(), 1, set())[0]
        second = pick.choose(self.clips, CampaignSpec(), 1, {first.key})[0]
        self.assertNotEqual(first.key, second.key)

    def test_reuse_when_everything_is_used(self):
        every = {c.key for c in self.clips}
        with self.assertLogs("campaign_to_video.pick", level="WARNING"):
            chosen = pick.choose(self.clips, CampaignSpec(), 2, every)
        self.assertEqual(len(chosen), 2)

    def test_brief_length_limits_apply(self):
        spec = CampaignSpec(min_len=20.0)
        self.assertEqual(set(self.names(pick.choose(self.clips, spec, 10, set()))), {"vertical_25.mp4", "wide_25.mp4"})

    def test_used_file_round_trip_and_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            self.assertEqual(pick.load_used(cache, CID), set())
            pick.save_used(cache, CID, {"a.mp4:1", "b.mp4:2"})
            self.assertEqual(pick.load_used(cache, CID), {"a.mp4:1", "b.mp4:2"})
            (cache / CID / "used_clips.json").write_text("{broken")
            with self.assertLogs("campaign_to_video.pick", level="WARNING"):
                self.assertEqual(pick.load_used(cache, CID), set())


@unittest.skipUnless(HAS_FFMPEG, "ffmpeg and ffprobe are required")
class AutoFlowTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.footage = self.root / "clips"
        self.footage.mkdir()
        make_clip(self.footage / "a.mp4", 12)
        make_clip(self.footage / "b.mp4", 14)
        make_clip(self.footage / "c.mp4", 16)
        self.fetched = []
        self.patches = [
            mock.patch.object(transcribe_module(), "model_cached", return_value=False),
            mock.patch.object(download, "download", side_effect=AssertionError("must not download")),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def page_file(self, page):
        path = self.root / "page.html"
        path.write_text(page, encoding="utf-8")
        return path

    def run_auto(self, page, *extra, source="file", footage=True):
        """Run the command. `source` is "file" (a saved page) or "url" (fetched, here from a fake)."""

        def fetch(u, *a, **k):
            self.fetched.append(u)
            return page

        page_path = self.page_file(page)
        first = str(page_path) if source == "file" else URL
        argv = [first, "--cache", str(self.root / "cache"), "--out", str(self.root / "out"),
                "--no-llm", "--retention", "off", "--layout", "crop", *extra]
        if footage:
            argv += ["--footage-dir", str(self.footage)]
        out = io.StringIO()
        with mock.patch.object(ingest, "fetch", fetch), contextlib.redirect_stdout(out):
            code = cli.main(argv)
        return code, out.getvalue()

    def ready(self):
        return sorted(p.name for p in (self.root / "out" / "ready").glob("*")) if (self.root / "out" / "ready").exists() else []

    def test_a_saved_page_is_all_it_needs(self):
        code, output = self.run_auto(make_page())
        self.assertEqual(code, auto.EXIT_OK, output)
        self.assertEqual(self.fetched, [])  # nothing was fetched: the page file was the source
        names = self.ready()
        self.assertEqual(len(names), 3)
        base = names[0].split(".")[0]
        self.assertEqual(sorted(n[len(base):] for n in names), [".checklist.txt", ".mp4", ".txt"])
        self.assertIn("QA passed", output)
        self.assertIn("#Show", (self.root / "out" / "ready" / f"{base}.txt").read_text())
        self.assertIn("CONFIRM BY HAND", (self.root / "out" / "ready" / f"{base}.checklist.txt").read_text())

    def test_the_campaign_is_named_from_the_page(self):
        self.run_auto(make_page())
        self.assertTrue(any(CID[:8] in n for n in self.ready()))

    def test_page_and_url_can_be_given_together(self):
        page_path = self.page_file(make_page())
        out = io.StringIO()
        argv = [URL, "--html", str(page_path), "--cache", str(self.root / "cache"), "--out", str(self.root / "out"),
                "--no-llm", "--retention", "off", "--layout", "crop", "--footage-dir", str(self.footage)]
        with mock.patch.object(ingest, "fetch", side_effect=AssertionError("must not fetch")), contextlib.redirect_stdout(out):
            self.assertEqual(cli.main(argv), auto.EXIT_OK)

    def test_a_url_alone_is_fetched_without_any_login(self):
        code, _ = self.run_auto(make_page(), source="url")
        self.assertEqual(code, auto.EXIT_OK)
        self.assertEqual(self.fetched, [URL])

    def test_the_logged_out_view_stops_and_says_how_to_save_the_page(self):
        code, output = self.run_auto(make_page(hidden=2), source="url")
        self.assertEqual(code, auto.EXIT_NEEDS_SOURCE)
        self.assertIn("pbpaste > page.html", output)
        self.assertIn("./campaign-to-video page.html", output)
        self.assertNotIn("login", output.lower().replace("logged-out", "").replace("logged in", ""))
        self.assertEqual(self.ready(), [])

    def test_partial_goes_on_and_marks_the_video_unchecked(self):
        code, output = self.run_auto(make_page(hidden=2), "--partial")
        self.assertEqual(code, auto.EXIT_QA_FAILED)
        self.assertIn("brief_complete", output)
        checklist = next(p for p in (self.root / "out" / "ready").glob("*.checklist.txt"))
        self.assertIn("brief_complete", checklist.read_text())

    def test_missing_page_file_is_a_clear_error(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertLogs("campaign_to_video", level="ERROR") as logs:
            code = cli.main([str(self.root / "nope.html"), "--cache", str(self.root / "cache"), "--out", str(self.root / "out")])
        self.assertEqual(code, auto.EXIT_INGEST)
        self.assertTrue(any("cannot read the saved page" in line for line in logs.output))

    def test_a_file_that_is_not_a_campaign_page_is_refused(self):
        code, _ = self.run_auto("<html>just some page</html>")
        self.assertEqual(code, auto.EXIT_INGEST)

    def test_thin_brief_is_blocked_with_a_reason(self):
        thin = make_page(guidelines="", extra={"description": "Clip it."})
        code, output = self.run_auto(thin)
        self.assertEqual(code, auto.EXIT_BLOCKED)
        self.assertIn("too thin", output)

    def test_count_makes_that_many_videos_from_different_clips(self):
        code, output = self.run_auto(make_page(), "-n", "2")
        self.assertEqual(code, auto.EXIT_OK, output)
        videos = [n for n in self.ready() if n.endswith(".mp4")]
        self.assertEqual(len(videos), 2)
        used = pick.load_used(self.root / "cache", CID)
        self.assertEqual(len(used), 2)
        # the next run takes the clip that is left
        self.run_auto(make_page())
        self.assertEqual(len(pick.load_used(self.root / "cache", CID)), 3)

    def test_no_footage_lists_the_manual_links(self):
        refs = [{"mediaType": "external", "url": "https://drive.google.com/drive/folders/FOLDER1"}]
        empty = self.root / "empty"
        empty.mkdir()
        self.footage = empty
        code, output = self.run_auto(make_page(refs=refs), "--no-download")
        self.assertEqual(code, auto.EXIT_NO_FOOTAGE)
        self.assertIn("FOLDER1", output)
        self.assertIn(str(empty), output)

    def test_clips_too_short_for_the_brief(self):
        for f in self.footage.iterdir():
            f.unlink()
        make_clip(self.footage / "tiny.mp4", 3)
        code, output = self.run_auto(make_page())
        self.assertEqual(code, auto.EXIT_NO_FOOTAGE)
        self.assertIn("length limits", output)

    def test_downloads_only_supported_brief_links_within_the_limit(self):
        for p in self.patches:
            p.stop()
        self.patches = [mock.patch.object(transcribe_module(), "model_cached", return_value=False)]
        self.patches[0].start()
        refs = [{"mediaType": "external", "url": f"https://www.dropbox.com/scl/fi/id{i}/clip{i}.mp4?rlkey=k"} for i in range(5)]
        refs.append({"mediaType": "external", "url": "https://drive.google.com/drive/folders/NOPE"})
        calls = []

        def fake_download(cand, dest, max_bytes, opener=None, max_files=6):
            calls.append((cand.kind, max_bytes))
            Path(dest).mkdir(parents=True, exist_ok=True)  # the real downloader does this too
            make_clip(Path(dest) / f"got{len(calls)}.mp4", 12)
            return []

        with mock.patch.object(download, "download", fake_download), mock.patch.object(download, "_gdown_available", return_value=False), mock.patch.object(download, "plan_downloads", lambda links, opener=None: [download.classify(u) for u in links]):
            code, output = self.run_auto(make_page(refs=refs), "--link-limit", "2", "--max-mb", "50", footage=False)
        self.assertEqual(len(calls), 2)
        self.assertTrue(all(k == "dropbox_file" and m == 50 * 1024 * 1024 for k, m in calls))
        self.assertEqual(code, auto.EXIT_OK, output)

    def test_checklist_carries_failed_checks_and_the_posting_window(self):
        self.run_auto(make_page(hidden=1), "--partial")
        text = next(p for p in (self.root / "out" / "ready").glob("*.checklist.txt")).read_text()
        self.assertIn("FAILED CHECKS", text)
        self.assertIn("SUGGESTED POSTING TIME", text)


def transcribe_module():
    from campaign_to_video import transcribe

    return transcribe






class WrapperTests(unittest.TestCase):
    def test_wrapper_script_runs_from_any_folder(self):
        script = Path(__file__).resolve().parents[1] / "campaign-to-video"
        self.assertTrue(os.access(script, os.X_OK))
        with tempfile.TemporaryDirectory() as tmp:
            result = subprocess.run([str(script), "--help"], capture_output=True, text=True, cwd=tmp)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("auto", result.stdout)
        self.assertNotIn("login", result.stdout)


if __name__ == "__main__":
    unittest.main()
