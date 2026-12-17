import argparse
import io
import json
import types
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from campaign_to_video import cli, download  # noqa: E402

HAS_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
CID = "11111111-2222-3333-4444-555555555555"


class FakeResponse:
    def __init__(self, body=b"", headers=None):
        self._buf = io.BytesIO(body)
        self.headers = headers or {}

    def read(self, n=-1):
        return self._buf.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def opener_for(body, headers=None):
    calls = []

    def opener(req):
        calls.append((req.get_method(), req.full_url))
        return FakeResponse(body, headers)

    opener.calls = calls
    return opener


class ClassifyTests(unittest.TestCase):
    def kinds(self, url):
        return download.classify(url).kind

    def test_kinds(self):
        self.assertEqual(self.kinds("https://drive.google.com/file/d/ABC123/view?usp=sharing"), "drive_file")
        self.assertEqual(self.kinds("https://drive.google.com/open?id=ABC123"), "drive_file")
        self.assertEqual(self.kinds("https://drive.google.com/drive/folders/XYZ"), "drive_folder")
        self.assertEqual(self.kinds("https://www.dropbox.com/scl/fo/abc/def?rlkey=k&dl=0"), "dropbox_folder")
        self.assertEqual(self.kinds("https://www.dropbox.com/scl/fi/abc/clip.mp4?rlkey=k"), "dropbox_file")
        self.assertEqual(self.kinds("https://youtu.be/AAA"), "youtube")
        self.assertEqual(self.kinds("https://www.dropbox.com/x/clip.mp4"), "direct")

    def test_unknown_hosts_are_not_supported(self):
        c = download.classify("https://evil.example.com/clip.mp4")
        self.assertEqual((c.kind, c.supported), ("unsupported", False))

    def test_http_is_refused(self):
        c = download.classify("http://www.dropbox.com/scl/fi/abc/clip.mp4")
        self.assertFalse(c.supported)
        self.assertIn("https", c.note)

    def test_youtube_needs_ytdlp(self):
        with mock.patch.object(download, "_ytdlp_command", return_value=None):
            c = download.classify("https://youtu.be/AAA")
        self.assertFalse(c.supported)
        self.assertIn("yt-dlp", c.note)
        with mock.patch.object(download, "_ytdlp_command", return_value=["yt-dlp"]):
            self.assertTrue(download.classify("https://youtu.be/AAA").supported)

    def test_only_single_youtube_videos_are_supported(self):
        with mock.patch.object(download, "_ytdlp_command", return_value=["yt-dlp"]):
            for url in (
                "https://www.youtube.com/watch?v=AAA&t=5s",
                "https://youtu.be/AAA?si=x",
                "https://www.youtube.com/shorts/AAA",
                "https://m.youtube.com/watch?v=AAA",
            ):
                self.assertTrue(download.classify(url).supported, url)
            for url in (
                "https://www.youtube.com/@SomeChannel",
                "https://www.youtube.com/@SomeChannel/videos",
                "https://www.youtube.com/playlist?list=PL123",
                "https://www.youtube.com/results?search_query=cats",
                "https://www.youtube.com/channel/UC123",
                "https://youtu.be/",
            ):
                c = download.classify(url)
                self.assertFalse(c.supported, url)
                self.assertEqual(c.kind, "unsupported")
                self.assertIn("channel or playlist", c.note)

    def test_drive_folder_needs_gdown(self):
        url = "https://drive.google.com/drive/folders/FOLDER1?usp=sharing"
        with mock.patch.object(download, "_gdown_available", return_value=False):
            c = download.classify(url)
        self.assertEqual((c.kind, c.supported), ("drive_folder", False))
        self.assertIn("gdown", c.note)
        with mock.patch.object(download, "_gdown_available", return_value=True):
            c = download.classify(url)
        self.assertEqual((c.kind, c.supported), ("drive_folder", True))

    def test_request_urls(self):
        drive = download.request_url(download.classify("https://drive.google.com/file/d/ABC123/view"))
        self.assertIn("id=ABC123", drive)
        self.assertTrue(drive.startswith("https://drive.usercontent.google.com/"))
        box = download.request_url(download.classify("https://www.dropbox.com/scl/fi/a/b.mp4?rlkey=k&dl=0"))
        self.assertIn("dl=1", box)
        self.assertNotIn("dl=0", box)


class YtdlpLookupTests(unittest.TestCase):
    def test_project_copy_wins_then_module_then_path(self):
        own = Path("/project/.venv-ytdlp/bin/yt-dlp")
        with mock.patch.object(download, "_project_ytdlp", return_value=own):
            self.assertEqual(download._ytdlp_command(), [str(own)])
        with mock.patch.object(download, "_project_ytdlp", return_value=None), mock.patch.object(download.importlib.util, "find_spec", return_value=object()):
            self.assertEqual(download._ytdlp_command(), [sys.executable, "-m", "yt_dlp"])
        with mock.patch.object(download, "_project_ytdlp", return_value=None), mock.patch.object(download.importlib.util, "find_spec", return_value=None), mock.patch.object(download.shutil, "which", return_value="/usr/bin/yt-dlp"):
            self.assertEqual(download._ytdlp_command(), ["/usr/bin/yt-dlp"])
        with mock.patch.object(download, "_project_ytdlp", return_value=None), mock.patch.object(download.importlib.util, "find_spec", return_value=None), mock.patch.object(download.shutil, "which", return_value=None):
            self.assertIsNone(download._ytdlp_command())


CONFIRM_PAGE = (
    '<html><head><title>Google Drive - Virus scan warning</title></head><body>'
    '<form id="download-form" action="https://drive.usercontent.google.com/download" method="get">'
    '<input type="hidden" name="id" value="FILE1"><input type="hidden" name="export" value="download">'
    '<input type="hidden" name="confirm" value="t"><input type="hidden" name="uuid" value="abc-123">'
    '</form></body></html>'
)
QUOTA_PAGE = "<html><head><title>Google Drive - Quota exceeded</title></head><body>Too many users</body></html>"


class NameTests(unittest.TestCase):
    def test_sanitise_blocks_traversal(self):
        self.assertEqual(download.sanitise_name("../../etc/passwd.mp4", "x"), "passwd.mp4")
        self.assertEqual(download.sanitise_name("a\\b\\c.mp4", "x"), "c.mp4")
        self.assertEqual(download.sanitise_name("..", "fallback.mp4"), "fallback.mp4")
        self.assertEqual(download.sanitise_name("we$ird na<me>.mp4", "x"), "we_ird na_me_.mp4")


@unittest.skipUnless(HAS_FFMPEG, "ffmpeg and ffprobe are required")
class DownloadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.video = Path(cls.tmp.name) / "v.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=15:duration=1",
             "-c:v", "libx264", "-pix_fmt", "yuv420p", str(cls.video)],
            check=True,
        )
        cls.video_bytes = cls.video.read_bytes()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        self._dest = tempfile.TemporaryDirectory()
        self.dest = Path(self._dest.name) / "footage"

    def tearDown(self):
        self._dest.cleanup()

    def test_direct_download_uses_header_filename_and_validates(self):
        cand = download.classify("https://www.dropbox.com/scl/fi/a/b.mp4?rlkey=k")
        opener = opener_for(self.video_bytes, {"Content-Type": "video/mp4", "Content-Disposition": 'attachment; filename="../Clip One.mp4"'})
        files = download.download(cand, self.dest, opener=opener)
        self.assertEqual([f.name for f in files], ["Clip One.mp4"])
        self.assertEqual(files[0].parent, self.dest)
        self.assertEqual(opener.calls[0][0], "GET")

    def test_html_page_is_rejected(self):
        cand = download.classify("https://drive.google.com/file/d/ABC123/view")
        opener = opener_for(b"<html>quota exceeded</html>", {"Content-Type": "text/html; charset=utf-8"})
        with self.assertRaises(download.DownloadError):
            download.download(cand, self.dest, opener=opener)

    def test_declared_size_over_cap(self):
        cand = download.classify("https://www.dropbox.com/scl/fi/a/b.mp4")
        opener = opener_for(b"x", {"Content-Length": str(10 * 1024 * 1024)})
        with self.assertRaises(download.DownloadError) as ctx:
            download.download(cand, self.dest, max_bytes=1024 * 1024, opener=opener)
        self.assertIn("cap", str(ctx.exception))

    def test_streamed_size_over_cap_removes_partial_file(self):
        cand = download.classify("https://www.dropbox.com/scl/fi/a/b.mp4")
        opener = opener_for(b"x" * (3 * 1024 * 1024), {"Content-Type": "video/mp4"})
        with self.assertRaises(download.DownloadError):
            download.download(cand, self.dest, max_bytes=1024 * 1024, opener=opener)
        self.assertEqual(list(self.dest.glob("*")), [])

    def test_non_video_content_is_deleted(self):
        cand = download.classify("https://www.dropbox.com/scl/fi/a/b.mp4")
        opener = opener_for(b"this is not a video", {"Content-Type": "video/mp4"})
        with self.assertRaises(download.DownloadError):
            download.download(cand, self.dest, opener=opener)
        self.assertEqual(list(self.dest.glob("*")), [])

    def test_zip_keeps_only_flat_videos(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("folder/clip1.mp4", self.video_bytes)
            zf.writestr("../evil.mp4", self.video_bytes)
            zf.writestr("run.sh", "echo hi")
            zf.writestr("notes.txt", "text")
        cand = download.classify("https://www.dropbox.com/scl/fo/abc/def?rlkey=k")
        files = download.download(cand, self.dest, opener=opener_for(buf.getvalue(), {"Content-Type": "application/zip", "Content-Disposition": 'attachment; filename="pack.zip"'}))
        names = sorted(f.name for f in files)
        self.assertEqual(names, ["clip1.mp4", "evil.mp4"])
        self.assertTrue(all(f.parent == self.dest for f in files))
        self.assertEqual(sorted(p.name for p in self.dest.iterdir()), names)  # zip removed, no scripts kept
        self.assertFalse((self.dest.parent / "evil.mp4").exists())

    # ---- Drive pages: confirmation step and download limits

    def drive_cand(self):
        return download.Candidate("https://drive.google.com/file/d/FILE1/view", "drive_file", True)

    def test_drive_confirmation_page_is_followed_once(self):
        urls = []

        def opener(req):
            urls.append(req.full_url)
            if len(urls) == 1:
                return FakeResponse(CONFIRM_PAGE.encode(), {"Content-Type": "text/html; charset=utf-8"})
            return FakeResponse(self.video_bytes, {"Content-Type": "video/mp4", "Content-Disposition": 'attachment; filename="big.mp4"'})

        files = download.download(self.drive_cand(), self.dest, opener=opener)
        self.assertEqual([f.name for f in files], ["big.mp4"])
        self.assertEqual(len(urls), 2)
        self.assertTrue(urls[1].startswith("https://drive.usercontent.google.com/download?"))
        for part in ("id=FILE1", "confirm=t", "uuid=abc-123", "export=download"):
            self.assertIn(part, urls[1])

    def test_confirmation_is_not_followed_twice(self):
        calls = []

        def opener(req):
            calls.append(req.full_url)
            return FakeResponse(CONFIRM_PAGE.encode(), {"Content-Type": "text/html"})

        with self.assertRaises(download.DownloadError):
            download.download(self.drive_cand(), self.dest, opener=opener)
        self.assertEqual(len(calls), 2)  # the original request and one follow-up, then it gives up

    def test_confirmation_form_pointing_elsewhere_is_ignored(self):
        evil = CONFIRM_PAGE.replace("drive.usercontent.google.com", "evil.example.com")
        calls = []

        def opener(req):
            calls.append(req.full_url)
            return FakeResponse(evil.encode(), {"Content-Type": "text/html"})

        with self.assertRaises(download.DownloadError):
            download.download(self.drive_cand(), self.dest, opener=opener)
        self.assertEqual(len(calls), 1)  # never sent to the other host

    def test_quota_page_is_named(self):
        opener = opener_for(QUOTA_PAGE.encode(), {"Content-Type": "text/html"})
        with self.assertRaises(download.DownloadError) as ctx:
            download.download(self.drive_cand(), self.dest, opener=opener)
        self.assertIn("Quota exceeded", str(ctx.exception))
        self.assertIn("download-limit", str(ctx.exception))

    def test_folder_tries_past_a_limit_page_until_enough_files_are_saved(self):
        cand = download.Candidate(self.FOLDER, "drive_folder", True)
        order = []

        def opener(req):
            order.append(req.full_url.split("id=")[1].split("&")[0])
            if len(order) == 1:
                return FakeResponse(QUOTA_PAGE.encode(), {"Content-Type": "text/html"})
            return FakeResponse(self.video_bytes, {"Content-Type": "video/mp4", "Content-Disposition": f'attachment; filename="ok{len(order)}.mp4"'})

        entries = [("id1", "a.mp4"), ("id2", "b.mp4"), ("id3", "c.mp4"), ("id4", "d.mp4")]
        with self.fake_listing(entries), self.assertLogs("campaign_to_video.download", level="WARNING"):
            files = download.download(cand, self.dest, opener=opener, max_files=2)
        self.assertEqual(len(files), 2)
        self.assertEqual(order, ["id1", "id2", "id3"])  # a failed, b and c worked, d never tried

    def test_folder_gives_up_after_three_times_the_wanted_files(self):
        cand = download.Candidate(self.FOLDER, "drive_folder", True)
        calls = []

        def opener(req):
            calls.append(req.full_url)
            return FakeResponse(QUOTA_PAGE.encode(), {"Content-Type": "text/html"})

        entries = [(f"id{i}", f"{i:02d}.mp4") for i in range(20)]
        with self.fake_listing(entries), self.assertLogs("campaign_to_video.download", level="WARNING"):
            with self.assertRaises(download.DownloadError) as ctx:
                download.download(cand, self.dest, opener=opener, max_files=2)
        self.assertEqual(len(calls), 6)  # 2 wanted x 3
        self.assertIn("Quota exceeded", str(ctx.exception))
        self.assertIn("last problem", str(ctx.exception))

    def test_a_downloaded_document_is_named_when_it_is_not_a_video(self):
        opener = opener_for(b"%PDF-1.4 not a video", {"Content-Type": "application/pdf", "Content-Disposition": 'attachment; filename="Brand Guide.pdf"'})
        with self.assertRaises(download.DownloadError) as ctx, self.assertLogs("campaign_to_video.download", level="WARNING"):
            download.download(self.drive_cand(), self.dest, opener=opener)
        self.assertIn("not a video", str(ctx.exception))
        self.assertIn("Brand Guide.pdf", str(ctx.exception))
        self.assertEqual(list(self.dest.glob("*")), [])

    def test_empty_folder_is_explained(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("Shared Folder/", "")  # what Dropbox sends for an empty shared folder
        cand = download.classify("https://www.dropbox.com/scl/fo/abc/def?rlkey=k")
        with self.assertRaises(download.DownloadError) as ctx:
            download.download(cand, self.dest, opener=opener_for(buf.getvalue(), {"Content-Type": "application/zip"}))
        self.assertIn("empty", str(ctx.exception))
        self.assertEqual(list(self.dest.glob("*")), [])

    def test_folder_without_videos_names_what_it_holds(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("notes.txt", "text")
            zf.writestr("brief.pdf", "pdf")
        cand = download.classify("https://www.dropbox.com/scl/fo/abc/def?rlkey=k")
        with self.assertRaises(download.DownloadError) as ctx:
            download.download(cand, self.dest, opener=opener_for(buf.getvalue(), {"Content-Type": "application/zip"}))
        message = str(ctx.exception)
        self.assertIn("2 file(s) but no video files", message)
        self.assertIn(".pdf", message)
        self.assertIn(".txt", message)

    def test_name_collisions_get_suffix(self):
        cand = download.classify("https://www.dropbox.com/scl/fi/a/b.mp4")
        headers = {"Content-Type": "video/mp4", "Content-Disposition": 'attachment; filename="same.mp4"'}
        first = download.download(cand, self.dest, opener=opener_for(self.video_bytes, headers))
        second = download.download(cand, self.dest, opener=opener_for(self.video_bytes, headers))
        self.assertNotEqual(first[0], second[0])

    def test_unsupported_candidate_refused(self):
        with self.assertRaises(download.DownloadError):
            download.download(download.classify("https://evil.example.com/page"), self.dest)

    # ---- YouTube through yt-dlp (the program is faked)

    def run_youtube(self, completed=None, error=None):
        cand = download.Candidate("https://www.youtube.com/watch?v=AAA", "youtube", True)
        calls = []
        real_run = subprocess.run

        def fake_run(cmd, **kwargs):
            if cmd[:1] != ["py"]:
                return real_run(cmd, **kwargs)  # ffprobe and friends still run for real
            calls.append(cmd)
            if error is not None:
                if error.returncode == 101:  # yt-dlp finished the download, then stopped at --max-downloads
                    (self.dest / "AAA.mp4").write_bytes(self.video_bytes)
                raise error
            (self.dest / "AAA.mp4").write_bytes(self.video_bytes)
            return completed or types.SimpleNamespace(stdout=f"{self.dest / 'AAA.mp4'}\n", stderr="", returncode=0)

        with mock.patch.object(download, "_ytdlp_command", return_value=["py", "-m", "yt_dlp"]), mock.patch.object(download.subprocess, "run", fake_run):
            try:
                return download.download(cand, self.dest, max_bytes=50 * 1024 * 1024), calls
            except download.DownloadError as exc:
                return exc, calls

    def test_youtube_downloads_one_video_with_safe_options(self):
        files, calls = self.run_youtube()
        self.assertEqual([f.name for f in files], ["AAA.mp4"])
        cmd = calls[0]
        self.assertEqual(cmd[:3], ["py", "-m", "yt_dlp"])
        for flag in ("--no-playlist", "--max-downloads", "--max-filesize"):
            self.assertIn(flag, cmd)
        self.assertEqual(cmd[cmd.index("--playlist-items") + 1], "1")
        self.assertEqual(cmd[cmd.index("--max-filesize") + 1], str(50 * 1024 * 1024))
        self.assertIn("height<=1080", cmd[cmd.index("-f") + 1])
        self.assertEqual(cmd[-1], "https://www.youtube.com/watch?v=AAA")

    def test_youtube_exit_101_after_a_download_is_success(self):
        error = subprocess.CalledProcessError(101, ["yt-dlp"], output=f"{self.dest / 'AAA.mp4'}\n", stderr="max downloads reached")
        files, _ = self.run_youtube(error=error)
        self.assertEqual([f.name for f in files], ["AAA.mp4"])

    def test_youtube_failure_reports_the_tools_own_message(self):
        error = subprocess.CalledProcessError(1, ["yt-dlp"], output="", stderr="WARNING: x\nERROR: Video unavailable\nThis video is private")
        result, _ = self.run_youtube(error=error)
        self.assertIsInstance(result, download.DownloadError)
        self.assertIn("Video unavailable", str(result))
        self.assertIn("private", str(result))

    def test_youtube_nothing_downloaded_explains_the_likely_cause(self):
        result, _ = self.run_youtube(completed=types.SimpleNamespace(stdout="", stderr="", returncode=0))
        self.assertIsInstance(result, download.DownloadError)
        self.assertIn("size cap", str(result))

    def test_youtube_without_the_tool(self):
        cand = download.Candidate("https://youtu.be/AAA", "youtube", True)
        with mock.patch.object(download, "_ytdlp_command", return_value=None):
            with self.assertRaises(download.DownloadError) as ctx:
                download.download(cand, self.dest)
        self.assertIn("yt-dlp is not installed", str(ctx.exception))

    # ---- Drive folders through gdown (listing only) and the normal capped file download

    FOLDER = "https://drive.google.com/drive/folders/FOLDER1"

    def fake_listing(self, entries):
        return mock.patch.object(download, "list_drive_folder", return_value=entries)

    def drive_opener(self):
        calls = []

        def opener(req):
            calls.append(req.full_url)
            return FakeResponse(self.video_bytes, {"Content-Type": "video/mp4", "Content-Disposition": f'attachment; filename="clip-{len(calls)}.mp4"'})

        opener.calls = calls
        return opener

    def test_drive_folder_downloads_videos_only_in_name_order_up_to_the_limit(self):
        entries = [("id3", "c.mp4"), ("idn", "notes.pdf"), ("id1", "a.mp4"), ("id2", "b.mov"), ("id4", "d.mp4")]
        cand = download.Candidate(self.FOLDER, "drive_folder", True)
        opener = self.drive_opener()
        with self.fake_listing(entries):
            files = download.download(cand, self.dest, opener=opener, max_files=3)
        self.assertEqual(len(files), 3)
        fetched = [url.split("id=")[1].split("&")[0] for url in opener.calls]
        self.assertEqual(fetched, ["id1", "id2", "id3"])  # a, b, c: not the pdf, not past the limit
        self.assertTrue(all("drive.usercontent.google.com" in url for url in opener.calls))

    def test_drive_folder_files_keep_the_size_cap(self):
        cand = download.Candidate(self.FOLDER, "drive_folder", True)

        def opener(req):
            return FakeResponse(b"x", {"Content-Type": "video/mp4", "Content-Length": str(10 * 1024 * 1024)})

        with self.fake_listing([("id1", "a.mp4")]), self.assertLogs("campaign_to_video.download", level="WARNING") as logs:
            with self.assertRaises(download.DownloadError):
                download.download(cand, self.dest, max_bytes=1024 * 1024, opener=opener)
        self.assertTrue(any("cap" in line for line in logs.output))

    def test_drive_folder_skips_a_failed_file_and_keeps_the_rest(self):
        cand = download.Candidate(self.FOLDER, "drive_folder", True)
        state = {"n": 0}

        def opener(req):
            state["n"] += 1
            if state["n"] == 1:
                return FakeResponse(b"<html>quota</html>", {"Content-Type": "text/html"})
            return FakeResponse(self.video_bytes, {"Content-Type": "video/mp4", "Content-Disposition": 'attachment; filename="ok.mp4"'})

        with self.fake_listing([("id1", "a.mp4"), ("id2", "b.mp4")]), self.assertLogs("campaign_to_video.download", level="WARNING"):
            files = download.download(cand, self.dest, opener=opener)
        self.assertEqual([f.name for f in files], ["ok.mp4"])

    def test_empty_drive_folder_and_folder_without_videos(self):
        cand = download.Candidate(self.FOLDER, "drive_folder", True)
        with self.fake_listing([]):
            with self.assertRaises(download.DownloadError) as ctx:
                download.download(cand, self.dest)
        self.assertIn("empty", str(ctx.exception))
        with self.fake_listing([("a", "brief.pdf"), ("b", "logo.png")]):
            with self.assertRaises(download.DownloadError) as ctx:
                download.download(cand, self.dest)
        self.assertIn("2 file(s) but no videos", str(ctx.exception))
        self.assertIn(".pdf", str(ctx.exception))

    def test_listing_uses_gdown_without_downloading_or_saving_cookies(self):
        seen = {}

        def download_folder(**kwargs):
            seen.update(kwargs)
            return [types.SimpleNamespace(id="id1", path="Folder/a.mp4"), types.SimpleNamespace(id="id2", path="Folder/sub/b.mov")]

        fake = types.ModuleType("gdown")
        fake.download_folder = download_folder
        with mock.patch.dict(sys.modules, {"gdown": fake}):
            self.assertEqual(download.list_drive_folder(self.FOLDER), [("id1", "a.mp4"), ("id2", "b.mov")])
        self.assertTrue(seen["skip_download"])
        self.assertTrue(seen["remaining_ok"])
        self.assertFalse(seen["use_cookies"])
        self.assertEqual(seen["url"], self.FOLDER)

    def test_listing_a_private_folder_gives_a_clear_error(self):
        def download_folder(**kwargs):
            raise RuntimeError("Failed to retrieve folder contents")

        fake = types.ModuleType("gdown")
        fake.download_folder = download_folder
        with mock.patch.dict(sys.modules, {"gdown": fake}):
            with self.assertRaises(download.DownloadError) as ctx:
                download.list_drive_folder(self.FOLDER)
        self.assertIn("may be private", str(ctx.exception))

    def test_listing_without_gdown(self):
        with mock.patch.dict(sys.modules, {"gdown": None}):  # makes the import fail
            with self.assertRaises(download.DownloadError) as ctx:
                download.list_drive_folder(self.FOLDER)
        self.assertIn("gdown is not installed", str(ctx.exception))

    def test_plan_makes_no_size_requests_for_folders_and_youtube(self):
        opener = opener_for(b"", {"Content-Length": "1"})
        with mock.patch.object(download, "_gdown_available", return_value=True), mock.patch.object(download, "_ytdlp_command", return_value=["y"]):
            cands = download.plan_downloads([self.FOLDER, "https://youtu.be/AAA"], opener)
        self.assertEqual([c.size for c in cands], [None, None])
        self.assertEqual(opener.calls, [])

    def test_head_size(self):
        cand = download.classify("https://www.dropbox.com/scl/fi/a/b.mp4")
        opener = opener_for(b"", {"Content-Length": "2048"})
        self.assertEqual(download.head_size(cand, opener), 2048)
        self.assertEqual(opener.calls[0][0], "HEAD")
        self.assertIsNone(download.head_size(download.classify("https://drive.google.com/file/d/A/view"), opener))


class FootageCommandTests(unittest.TestCase):
    def page(self):
        detail = {
            "id": CID,
            "name": "Example",
            "description": "Clip the show.",
            "configuration": {
                "content": {"contentTypes": [{"name": "Clipping"}], "guidelines": "Official footage only"},
                "referenceMaterial": [
                    {"mediaType": "external", "url": "https://drive.google.com/file/d/ABC123/view"},
                    {"mediaType": "external", "url": "https://drive.google.com/drive/folders/FOLDER1"},
                ],
                "payoutModel": [{"platform": "tiktok", "rate": 100, "minPayout": 100, "maxPayout": 1000}],
            },
        }
        queries = [{"queryKey": ["campaigns", "detail", CID], "state": {"data": detail}}]
        flight = '0:{"state":{"queries":' + json.dumps(queries) + "}}"
        return "<script>self.__next_f.push([1," + json.dumps(flight) + "])</script>"

    def args(self, tmp, **kw):
        page = Path(tmp) / "page.html"
        page.write_text(self.page(), encoding="utf-8")
        base = dict(url=f"https://example.com/c/campaigns/{CID}", html=page, cache=Path(tmp) / "cache", yes=False, max_mb=10, limit=3, files_per_folder=6)
        base.update(kw)
        return argparse.Namespace(**base)

    def test_dry_run_downloads_nothing(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(download, "download", side_effect=AssertionError("must not download")):
            self.assertEqual(cli.footage(self.args(tmp)), 0)
            self.assertFalse((Path(tmp) / "cache" / "footage").exists())

    def test_yes_downloads_only_supported_links(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp) / "got.mp4"
            fake.write_bytes(b"x")
            # without gdown a Drive folder cannot be listed, so only the Drive file is fetched
            with mock.patch.object(download, "_gdown_available", return_value=False), mock.patch.object(download, "download", return_value=[fake]) as dl:
                self.assertEqual(cli.footage(self.args(tmp, yes=True)), 0)
            self.assertEqual(dl.call_count, 1)  # the Drive folder is skipped
            self.assertEqual(dl.call_args[0][0].kind, "drive_file")

    def test_files_per_folder_reaches_the_downloader(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp) / "got.mp4"
            fake.write_bytes(b"x")
            with mock.patch.object(download, "download", return_value=[fake]) as dl:
                cli.footage(self.args(tmp, yes=True, files_per_folder=2))
            self.assertEqual(dl.call_args.kwargs["max_files"], 2)

    def test_yes_with_all_failures_returns_error_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(download, "download", side_effect=download.DownloadError("nope")):
                self.assertEqual(cli.footage(self.args(tmp, yes=True)), 6)


if __name__ == "__main__":
    unittest.main()
