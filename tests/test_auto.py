import contextlib
import http.server
import io
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from campaign_to_video import auth, auto, cli, download, ingest, pick  # noqa: E402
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


@contextlib.contextmanager
def serve(handler_class):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler_class)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()


class PageShapeTests(unittest.TestCase):
    def test_finds_detail_in_the_second_array(self):
        data = ingest.find_campaign(make_page())
        self.assertEqual(data["name"], "Example Show")

    def test_login_signal(self):
        self.assertTrue(ingest.is_logged_in(make_page(logged_in=True)))
        self.assertFalse(ingest.is_logged_in(make_page(logged_in=False)))
        self.assertIsNone(ingest.is_logged_in("<html>nothing</html>"))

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


class CookieFetchTests(unittest.TestCase):
    def test_cookie_is_sent_to_an_allowed_host(self):
        seen = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                seen.append(self.headers.get("Cookie"))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"hello")

            def log_message(self, *a):
                pass

        with serve(Handler) as port:
            self.assertEqual(ingest.fetch(f"http://127.0.0.1:{port}/", cookie="a=b; c=d", cookie_hosts=("127.0.0.1",)), "hello")
        self.assertEqual(seen, ["a=b; c=d"])

    def test_cookie_is_not_sent_to_other_hosts_and_the_secret_is_not_logged(self):
        seen = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                seen.append(self.headers.get("Cookie"))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok")

            def log_message(self, *a):
                pass

        with serve(Handler) as port, self.assertLogs("campaign_to_video.ingest", level="WARNING") as logs:
            ingest.fetch(f"http://localhost:{port}/", cookie="secret=topsecret", cookie_hosts=("contentrewards.com",))
        self.assertEqual(seen, [None])
        self.assertFalse(any("topsecret" in line for line in logs.output))

    def test_redirect_to_another_host_drops_the_cookie(self):
        seen_other = []

        class Other(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                seen_other.append(self.headers.get("Cookie"))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"landed")

            def log_message(self, *a):
                pass

        with serve(Other) as other_port:
            class First(http.server.BaseHTTPRequestHandler):
                def do_GET(self):
                    self.send_response(302)
                    self.send_header("Location", f"http://localhost:{other_port}/")  # a different host name
                    self.end_headers()

                def log_message(self, *a):
                    pass

            with serve(First) as first_port:
                body = ingest.fetch(f"http://127.0.0.1:{first_port}/", cookie="sid=abc", cookie_hosts=("127.0.0.1",))
        self.assertEqual(body, "landed")
        self.assertEqual(seen_other, [None])

    def test_redirect_inside_the_allowed_host_keeps_the_cookie(self):
        seen = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                seen.append((self.path, self.headers.get("Cookie")))
                if self.path == "/start":
                    self.send_response(302)
                    self.send_header("Location", "/final")
                    self.end_headers()
                else:
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b"done")

            def log_message(self, *a):
                pass

        with serve(Handler) as port:
            ingest.fetch(f"http://127.0.0.1:{port}/start", cookie="sid=abc", cookie_hosts=("127.0.0.1",))
        self.assertEqual(seen, [("/start", "sid=abc"), ("/final", "sid=abc")])

    def test_fetch_errors_do_not_leak_the_cookie(self):
        with self.assertRaises(ingest.IngestError) as ctx:
            ingest.fetch("http://127.0.0.1:1/", cookie="sid=topsecret", cookie_hosts=("127.0.0.1",))
        self.assertNotIn("topsecret", str(ctx.exception))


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

    def test_logged_out_cache_is_not_reused_once_a_session_exists(self):
        ingest.ingest(URL, self.cache, fetcher=self.fetcher(make_page(hidden=2)), ttl_hours=6)
        full = ingest.ingest(URL, self.cache, fetcher=self.fetcher(make_page(logged_in=True)), ttl_hours=6, cookie="sid=1")
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(self.calls[1][1], "sid=1")
        self.assertFalse(full["restricted"])
        self.assertTrue(full["authenticated"])

    def test_corrupt_cache_is_ignored(self):
        (self.cache / CID).mkdir(parents=True)
        (self.cache / CID / "raw.json").write_text("{broken")
        with self.assertLogs("campaign_to_video.ingest", level="WARNING"):
            ingest.ingest(URL, self.cache, fetcher=self.fetcher(make_page()), ttl_hours=6)
        self.assertEqual(len(self.calls), 1)

    def test_documents_never_get_the_cookie(self):
        refs = [{"mediaType": "external", "url": "https://docs.google.com/document/d/DOC1/edit"}]
        seen = []

        def fetch(url, cookie=None):
            seen.append((url, cookie))
            return make_page(refs=refs, logged_in=True) if "contentrewards" in url else "<p>doc text</p>"

        ingest.ingest(URL, self.cache, fetcher=fetch, cookie="sid=1")
        doc_calls = [c for c in seen if "docs.google.com" in c[0]]
        self.assertEqual(len(doc_calls), 1)
        self.assertIsNone(doc_calls[0][1])


class AuthTests(unittest.TestCase):
    def test_clean_cookie(self):
        self.assertEqual(auth.clean_cookie("Cookie: a=b; c=d\n"), "a=b; c=d")
        self.assertEqual(auth.clean_cookie("  a=b;\n  c=d  "), "a=b;c=d")
        for bad in ("", "   ", "nothing here", "Cookie:"):
            with self.assertRaises(auth.AuthError):
                auth.clean_cookie(bad)

    def test_environment_beats_the_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cookie"
            path.write_text("file=1\n")
            path.chmod(0o600)
            self.assertEqual(auth.load_cookie(path, {auth.ENV_VAR: "env=2"}), "env=2")
            self.assertEqual(auth.load_cookie(path, {}), "file=1")
            self.assertIsNone(auth.load_cookie(Path(tmp) / "missing", {}))

    def test_save_is_private(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "conf" / "cookie"
            auth.save_cookie("Cookie: sid=abc", path)
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(path.parent.stat().st_mode), 0o700)
            self.assertEqual(path.read_text().strip(), "sid=abc")
            auth.save_cookie("sid=new", path)  # overwrite keeps the permissions
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)

    def test_loose_permissions_warn(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cookie"
            path.write_text("sid=abc\n")
            path.chmod(0o644)
            with self.assertLogs("campaign_to_video.auth", level="WARNING") as logs:
                auth.load_cookie(path, {})
            self.assertTrue(any("chmod 600" in line for line in logs.output))
            self.assertFalse(any("sid=abc" in line for line in logs.output))

    def test_bad_file_gives_a_clear_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cookie"
            path.write_text("garbage")
            path.chmod(0o600)
            with self.assertRaises(auth.AuthError):
                auth.load_cookie(path, {})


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
        self.cookie_file = self.root / "no-cookie"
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

    def run_auto(self, page, *extra, url=URL, footage=True, env=None):
        def fetch(u, cookie=None):
            self.fetched.append((u, cookie))
            return page

        argv = [url, "--cache", str(self.root / "cache"), "--out", str(self.root / "out"),
                "--cookie-file", str(self.cookie_file), "--no-llm", "--retention", "off", "--layout", "crop", *extra]
        if footage:
            argv += ["--footage-dir", str(self.footage)]
        out = io.StringIO()
        with mock.patch.object(ingest, "fetch", fetch), mock.patch.dict(os.environ, env or {}), contextlib.redirect_stdout(out):
            code = cli.main(argv)
        return code, out.getvalue()

    def ready(self):
        return sorted(p.name for p in (self.root / "out" / "ready").glob("*")) if (self.root / "out" / "ready").exists() else []

    def test_one_command_makes_a_video_with_caption_and_checklist(self):
        code, output = self.run_auto(make_page())
        self.assertEqual(code, auto.EXIT_OK, output)
        names = self.ready()
        self.assertEqual(len(names), 3)
        base = names[0].split(".")[0]
        self.assertEqual(sorted(n[len(base):] for n in names), [".checklist.txt", ".mp4", ".txt"])
        self.assertIn("QA passed", output)
        self.assertIn("#Show", (self.root / "out" / "ready" / f"{base}.txt").read_text())
        self.assertIn("CONFIRM BY HAND", (self.root / "out" / "ready" / f"{base}.checklist.txt").read_text())

    def test_url_alone_is_the_auto_command(self):
        code, _ = self.run_auto(make_page())
        self.assertEqual(code, auto.EXIT_OK)
        self.assertEqual(self.fetched[0][0], URL)

    def test_restricted_brief_stops_with_login_help_before_any_work(self):
        code, output = self.run_auto(make_page(hidden=2))
        self.assertEqual(code, auto.EXIT_NEEDS_LOGIN)
        self.assertIn("login", output)
        self.assertIn("Cookie", output)
        self.assertEqual(self.ready(), [])

    def test_partial_goes_on_and_marks_the_video_unchecked(self):
        code, output = self.run_auto(make_page(hidden=2), "--partial")
        self.assertEqual(code, auto.EXIT_QA_FAILED)
        self.assertIn("brief_complete", output)
        checklist = next(p for p in (self.root / "out" / "ready").glob("*.checklist.txt"))
        self.assertIn("brief_complete", checklist.read_text())

    def test_saved_session_is_used_and_unlocks_the_full_brief(self):
        auth.save_cookie("sid=abc", self.cookie_file)
        code, _ = self.run_auto(make_page(logged_in=True))
        self.assertEqual(code, auto.EXIT_OK)
        self.assertEqual(self.fetched[0], (URL, "sid=abc"))

    def test_environment_cookie_is_used(self):
        code, _ = self.run_auto(make_page(logged_in=True), env={auth.ENV_VAR: "sid=fromenv"})
        self.assertEqual(code, auto.EXIT_OK)
        self.assertEqual(self.fetched[0][1], "sid=fromenv")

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

        def fake_download(cand, dest, max_bytes, opener=None):
            calls.append((cand.kind, max_bytes))
            Path(dest).mkdir(parents=True, exist_ok=True)  # the real downloader does this too
            make_clip(Path(dest) / f"got{len(calls)}.mp4", 12)
            return []

        empty = self.root / "dl"
        with mock.patch.object(download, "download", fake_download), mock.patch.object(download, "plan_downloads", lambda links, opener=None: [download.classify(u) for u in links]):
            self.footage = empty
            code, output = self.run_auto(make_page(refs=refs), "--link-limit", "2", "--max-mb", "50", footage=False)
        # footage goes to the cache folder when --footage-dir is not given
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


class LoginTests(unittest.TestCase):
    def run_login(self, page, typed="Cookie: sid=abc"):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cookie"
            args = cli._parser().parse_args(["login", "--cookie-file", str(path)])
            out = io.StringIO()
            with mock.patch.object(ingest, "fetch", lambda u, cookie=None: page), mock.patch("sys.stdin", io.StringIO(typed + "\n")), contextlib.redirect_stdout(out):
                code = auto.run_login(args)
            saved = path.read_text().strip() if path.exists() else None
            mode = stat.S_IMODE(path.stat().st_mode) if path.exists() else None
        return code, out.getvalue(), saved, mode

    def test_good_cookie_is_checked_then_saved_privately(self):
        code, output, saved, mode = self.run_login(make_page(logged_in=True))
        self.assertEqual((code, saved, mode), (0, "sid=abc", 0o600))
        self.assertIn("Logged in", output)
        self.assertNotIn("sid=abc", output)

    def test_cookie_the_site_rejects_is_not_saved(self):
        code, output, saved, _ = self.run_login(make_page(logged_in=False))
        self.assertEqual(code, auth_exit())
        self.assertIsNone(saved)
        self.assertIn("not saved", output)

    def test_unusable_text_is_refused(self):
        code, _, saved, _ = self.run_login(make_page(logged_in=True), typed="just words")
        self.assertEqual(code, auth_exit())
        self.assertIsNone(saved)

    def test_page_without_a_signal_still_saves_with_a_note(self):
        code, output, saved, _ = self.run_login("<html>no data</html>")
        self.assertEqual((code, saved), (0, "sid=abc"))
        self.assertIn("no login signal", output)


def auth_exit():
    return auto.EXIT_INGEST


class WrapperTests(unittest.TestCase):
    def test_wrapper_script_runs_from_any_folder(self):
        script = Path(__file__).resolve().parents[1] / "campaign-to-video"
        self.assertTrue(os.access(script, os.X_OK))
        with tempfile.TemporaryDirectory() as tmp:
            result = subprocess.run([str(script), "--help"], capture_output=True, text=True, cwd=tmp)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("auto", result.stdout)
        self.assertIn("login", result.stdout)


if __name__ == "__main__":
    unittest.main()
